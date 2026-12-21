# 12. Multimodal and LoRA

> Scope: `python/sglang/srt/multimodal/` (`multimodal_processor_mixin.py`, `processors/`, `media_io.py`, `media_budget.py`, `modality.py`, `mrope_rope_index.py`, `vit_cuda_graph_runner.py`, `transport/`, `cache/`) and `python/sglang/srt/lora/` (`lora_manager.py`, `lora.py`, `layers.py`, `mem_pool.py`, `lora_registry.py`, `lora_config.py`, `eviction_policy.py`, `lora_drainer.py`, `lora_moe_runners.py`, `workspace.py`). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["Request with image, video or audio"] --> B["TokenizerManager: multimodal processor"]
  B --> C["Media loading: image, video, audio with byte budgets"]
  C --> D["Model processor: pixel tensors, placeholder expansion"]
  D --> E["M-RoPE positions for multimodal tokens"]
  E --> F["Tokenized request with mm_inputs"]
  F --> G["Scheduler: forward with mm features"]
  G --> H["ViT or encoder, optionally CUDA graphed"]
  H --> I["LLM forward"]
  J["Request with lora_path"] --> K["LoRARegistry: adapter name to path"]
  K --> L["LoRAManager: fetch adapter into a memory-pool slot"]
  L --> M["Layer wrappers: B(A(x)) added to the base output"]
  M --> I
  N["extra_key: adapter id"] --> O["Radix cache namespace"]
```

Two features that look unrelated but share a mechanism: both attach extra per-request data to a normal forward. Multimodal adds encoder features and expanded token ids; LoRA adds low-rank weight deltas. Both are resolved in the tokenizer manager, carried on the request, and consumed inside the model.

## What this part does

- **In:** media URLs, base64 payloads or precomputed embeddings; LoRA adapter names and paths; per-request flags.
- **Out:** `mm_inputs` on the tokenized request (pixel tensors, token spans, M-RoPE positions) and per-token LoRA ids with the adapter weights resident on device.
- **Why it exists:** a vision or audio encoder has a different preprocessing pipeline per model family, and adapters let one base model serve many fine-tunes at once without copying the base weights.

## File map

### Multimodal

| Path | One line |
| - | - |
| `multimodal/multimodal_processor_mixin.py` | `MultimodalProcessorMixin`: loads media, calls the HF processor on worker threads, moves results to CPU/host, validates inputs. |
| `multimodal/modality.py` | `Modality` (`IMAGE`, `VIDEO`, `AUDIO`) and `MultimodalInputFormat` (`NORMAL`, `PROCESSOR_OUTPUT`, `PRECOMPUTED_EMBEDDING`). |
| `multimodal/media_io.py` | `load_image`, `load_video`, `load_audio`, GPU image decode modes, error types. |
| `multimodal/media_budget.py` | `ByteBudget`, `MediaThreadPool`, `charge_media_bytes`, `charge_base64`: bounding memory of media decoding. |
| `multimodal/processors/` | One processor per model family (`qwen_vl.py`, `internvl.py`, `deepseek_vl_v2.py`, `gemma3.py`, `glm4v.py`, `kimi_vl.py`, ...), plus `base_processor.py` and `executor.py`. |
| `multimodal/mrope_rope_index.py` | M-RoPE position computation for multimodal tokens. |
| `multimodal/vit_cuda_graph_runner.py`, `internvl_vit_cuda_graph_runner.py`, `kimi_k3_vit_cuda_graph_runner.py` | CUDA graphs for vision encoders. |
| `multimodal/transport/`, `wire.py` | Moving media and features between the HTTP process and the encoder process. |
| `multimodal/cache/`, `vision_geometry_cache.py` | Caching processed media. |
| `multimodal/encoder_preprocessing.py`, `serving_preprocessing.py` | The preprocessing split used by the encoder disaggregation path. |

### LoRA

| Path | One line |
| - | - |
| `lora/lora_config.py` | `LoRAConfig`: rank, alpha, target modules, added tokens; `from_dict`, `get_lora_config`. |
| `lora/lora_registry.py` | `LoRARef` (name, path, id) and `LoRARegistry`: which adapters exist and where. |
| `lora/lora.py` | `LoRALayer`, `LoRAAdapter`: loads adapter weights and normalizes HF names into SGLang's fused layout (`normalize_qkv_proj`, `normalize_gate_up_proj`, `_normalize_shared_expert_moe`, ...). |
| `lora/layers.py` | `BaseLayerWithLoRA` and wrappers for every layer type: `ColumnParallelLinearWithLoRA`, `MergedColumnParallelLinearWithLoRA`, `QKVParallelLinearWithLoRA`, `RowParallelLinearWithLoRA`, `ReplicatedLinearWithLoRA`, `VocabParallelEmbeddingWithLoRA`, `ParallelLMHeadWithLoRA`, `FusedMoEWithLoRA`, `get_lora_layer`. |
| `lora/mem_pool.py` | `LoRAMemoryPool`: device buffers for A/B weights per adapter slot, buffer init, load, remove. |
| `lora/lora_manager.py` | `LoRAManager`: adapter load/unload, `prepare_lora_batch`, CUDA graph batch info, memory pool, module wrapping. |
| `lora/eviction_policy.py` | `LRUEvictionPolicy`, `FIFOEvictionPolicy`. |
| `lora/lora_drainer.py` | Fair scheduling of many adapters under limited device slots. |
| `lora/lora_overlap_loader.py` | Load adapter weights while the GPU runs. |
| `lora/lora_moe_runners.py`, `lora_moe_runner_marlin.py` | LoRA for fused MoE experts. |
| `lora/workspace.py` | `LoraWorkspace`: shared slab of temporary tensors for LoRA stages. |
| `lora/utils.py` | `LoRABatchInfo`, `MoELoRABatchInfo`, `get_target_module_name`, `auto_detect_lora_target_modules`, segment helpers. |

## How it works, step by step

### 1. Multimodal input arrives

`GenerateReqInput` carries `image_data`, `video_data`, `audio_data` (URLs, base64, or already-processed tensors). `MultimodalInputFormat` describes which:

- `NORMAL`: raw media to be loaded and processed;
- `PROCESSOR_OUTPUT`: the HF processor's output is already there;
- `PRECOMPUTED_EMBEDDING`: embeddings instead of pixels.

`Modality.from_str` validates the modality name, and `_validate_one_modality` checks the shape of the list.

### 2. Loading media safely

`MultimodalProcessorMixin._load_single_item` (line 389) runs on a thread pool (`MediaThreadPool`, `media_budget.py`) and calls `load_image`, `load_video` or `load_audio`. Two protections matter:

- `ByteBudget` charges decoded bytes (`charge_media_bytes`, `charge_base64`), so a huge video cannot exhaust memory before it is even processed.
- GPU decode is optional (`GPUImageDecodeMode`), and fast-processor CUDA pools (`_FastProcessorCudaPools`) are reused across calls and released when idle.

Results are moved to host memory (`copy_to_host`, `_move_processor_output_to_cpu`) so the scheduler's tensors stay small.

### 3. The model processor

Each model family has a processor in `multimodal/processors/`, built on `base_processor.py`. It receives the loaded media plus the tokenizer and does what that model needs: resize and normalize images, sample video frames, compute audio mel features, and expand placeholder tokens (`<image>` → N image tokens). `executor.py` dispatches to the right processor, and `_initialize_processor` (line 180) builds the HF processor once per worker.

The output is a `MultimodalProcessorOutput`: pixel tensors, token spans, and per-item metadata such as grid sizes.

### 4. M-RoPE

Multimodal models often use M-RoPE (multimodal RoPE), where positions have separate time, height and width components. `mrope_rope_index.py` computes them from the image/video grid and the text positions, and the result travels on the request so the model's RoPE can use it.

### 5. The encoder forward

The vision encoder (ViT) runs inside the forward, before the language model. For fixed shapes it can be captured in a CUDA graph (`vit_cuda_graph_runner.py`, with InternVL and Kimi variants), which cuts launch overhead for every image. Under encoder disaggregation, the encoder can run in a separate process and the features are shipped over `transport/` / `wire.py`.

### 6. LoRA: registration and loading

`LoRARef` (`lora_registry.py`, line 113) is `(lora_name, lora_path, id)`, and `LoRARegistry` holds the set of adapters a server may serve. `--lora-paths` populates it at startup, and `/load_lora_adapter` / `unload_lora_adapter` change it at runtime.

`LoRAAdapter` (`lora.py`, line 59) loads the adapter checkpoint and **normalizes its names**: HF adapters name modules separately (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`), while the base model has fused `qkv_proj` and `gate_up_proj`. The `normalize_*` methods map one to the other, slice for the tensor-parallel layout, and handle MLA correction and shared-expert MoE.

### 7. LoRA: memory pool and batches

`LoRAMemoryPool` (`mem_pool.py`, line 134) holds device buffers: for each adapter slot, the A and B matrices for every wrapped module. Its size is bounded by `--max-loras-per-batch` and the pool's capacity; `EvictionPolicy` (LRU or FIFO) decides which adapter leaves when a new one needs a slot.

`LoRAManager.prepare_lora_batch` (line 541) builds the per-token mapping: each request has a `lora_id`, tokens are grouped into segments, and `LoRABatchInfo` records segment lengths and weight row indices so one kernel can serve a batch where different tokens use different adapters (or none). `fetch_new_loras` (line 498) loads weights for adapters not yet resident; `_notify_lora_slots_updated` tells the tree cache that adapter namespaces changed.

### 8. LoRA: the layer math

`get_lora_layer` (`layers.py`, line 1479) wraps a base module in the matching `*WithLoRA` class. For a column-parallel linear:

```python
def forward(self, x):
    base = self.base_layer(x)
    if not self.lora_active:
        return base
    A = self.A_buffer[self.lora_weights_id]     # [r, in]
    B = self.B_buffer[self.lora_weights_id]     # [out, r]
    return base + (x @ A.T @ B.T) * self.scaling
```

The actual kernels are batched (segmented over the batch's adapters), and `start_lora_a_overlap` lets the A multiplication overlap other work. For `RowParallelLinearWithLoRA`, the all-reduce can be skipped and fused with the LoRA delta. For `FusedMoEWithLoRA`, the expert-level A/B matrices are indexed per expert and per token.

### 9. Fairness: the drainer

With many adapters and few slots, a request for an adapter that is never resident could starve. `LoRADrainer` (`lora_drainer.py`, line 40) detects starving adapters in the waiting queue and starts drains: it stops admitting requests for currently-resident adapters so their slots can be freed and the starving one loaded. `can_schedule(req)` gates admission accordingly.

### 10. Cache interaction

Two LoRA-related namespaces matter to the radix cache (§04): `extra_key` isolates KV of different adapters in the tree, and `cache_salt` namespaces storage. They must be set consistently, or one adapter could read another's KV.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `Modality` | `modality.py` | `IMAGE`, `VIDEO`, `AUDIO`. |
| `MultimodalProcessorOutput` | `mm_utils.py` / processors | Pixel tensors, token spans, grid metadata, item lengths. |
| `MultimodalProcessorMixin` | `multimodal_processor_mixin.py` | HF processor, worker pool, media slots, CUDA pool, transport. |
| `ByteBudget` | `media_budget.py` | Remaining decoded byte budget and charge methods. |
| `LoRAConfig` | `lora_config.py` | Rank, alpha, target modules, added tokens, base model config. |
| `LoRARef` | `lora_registry.py` | `lora_name`, `lora_path`, `id`. |
| `LoRAAdapter` | `lora.py` | Normalized A/B weights per module. |
| `LoRAMemoryPool` | `mem_pool.py` | Per-slot A/B buffers, adapter uid → buffer id, shapes. |
| `LoRABatchInfo` / `MoELoRABatchInfo` | `lora/utils.py` | Segment lengths, weight indices, scalings, batch size. |
| `LRUEvictionPolicy` / `FIFOEvictionPolicy` | `eviction_policy.py` | Which adapter slot is reused. |

## Pseudocode

Multimodal preprocessing, simplified:

```python
def tokenize_mm(sub_req):
    media = load_media(sub_req.image_data, sub_req.video_data, sub_req.audio_data)  # budgeted, threaded
    out = processor(media, tokenizer, text=sub_req.text)      # pixel tensors + expanded ids
    positions = mrope_positions(out.grid, out.token_spans)
    return TokenizedGenerateReqInput(input_ids=out.input_ids,
                                     mm_inputs=out.mm_inputs,
                                     positions=positions, ...)
```

LoRA batch preparation, simplified:

```python
def prepare_lora_batch(forward_batch):
    lora_ids = [req.lora_id for req in forward_batch.reqs]
    for uid in lora_ids:
        if uid is not None and not pool.is_resident(uid):
            slot = pool.evict_if_needed()              # LRU or FIFO
            load_lora_weight_to_buffer(uid, slot)      # from CPU/disk
    seg_lens, weight_indices = segment_tokens(lora_ids, forward_batch)
    forward_batch.lora_batch_info = LoRABatchInfo(seg_lens, weight_indices, scalings)
```

A wrapped linear, simplified:

```python
def forward(self, x):
    out = self.base_layer(x)
    if self.lora_active:
        A = self.A_buffer[self.weight_index]          # gathered per segment
        B = self.B_buffer[self.weight_index]
        out = out + lora_bmm(x, A, B) * self.scaling
    return out
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--enable-multimodal` / model auto-detection | processor init | Enable media paths. |
| `--max-total-tokens`, media byte limits | `media_budget.py` | Decoded media memory cap. |
| `--mm-attention-backend`, vision flags | ViT runner | Encoder backend. |
| `--enable-multimodal-encoder-data-parallel` | DP for encoder | Split media across DP ranks. |
| `--enable-multimodal-cuda-graph` (and variants) | `vit_cuda_graph_runner.py` | Graph the ViT. |
| `--lora-paths` | `LoRARegistry` | Adapters available at startup. |
| `--max-loras-per-batch` | `LoRAMemoryPool` | Adapters resident per batch. |
| `--max-lora-rank` | `LoRAMemoryPool`, kernels | Maximum rank supported. |
| `--lora-target-modules` | `LoRAConfig` | Which modules get adapters. |
| `--lora-eviction-policy` (`lru`, `fifo`) | `eviction_policy.py` | Slot replacement. |
| `--enable-lora-overlap-load` | `lora_overlap_loader.py` | Load adapters concurrently with the GPU. |
| `--lora-drain-wait-timeout` | `LoRADrainer` | How long a drain may take. |

## How it connects

- **← From §02:** both features are resolved and validated in `TokenizerManager` before the request reaches the scheduler.
- **← From §04:** `extra_key` / `cache_salt` namespace LoRA KV in the radix tree, and the multimodal page-proof namespace keys media.
- **← From §05:** LoRA variants are part of the decode CUDA graph key; ViT graphs are separate runners.
- **← From §06:** vision and multimodal attention are backend paths.
- **← From §07:** adapters wrap the loaded linear layers; the base model is untouched.
- **← From §08:** added tokens from adapters change the tokenizer and embedding space.
- **→ To §13:** multimodal inputs produce placeholder spans that the chat template and parsers must know about.
- **→ To §14:** LoRA pool usage and media budget are observable.

## Not confirmed

- Each model family's multimodal processor has its own placeholder and resizing rules; I describe the shared mechanism, not all the processors.
- The exact LoRA kernel used per layer type depends on hardware and rank; the wrappers' math is summarized.
- Eviction and drainer defaults were not measured.
- Encoder disaggregation transport is only outlined.
