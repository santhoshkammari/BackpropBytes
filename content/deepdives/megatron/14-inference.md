# 14. Inference and generation

> Scope: `megatron/core/inference/` (`engines/`, `contexts/`, `text_generation_controllers/`, `text_generation_server/`, `sampling/`, `apis/`, `shards.py`, `disaggregation/`, `data_parallel_inference_coordinator/`, `model_inference_wrappers/`, `moe/`, `quantization/`, `config.py`, `inference_request.py`). Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    U["prompt or HTTP request"] --> API["MegatronLLM / MegatronAsyncLLM or server endpoint"]
    API --> CO["coordinator (optional): route across DP and prefill/decode shards"]
    CO --> EN["DynamicInferenceEngine or StaticInferenceEngine"]
    EN --> C["TextGenerationController: tokenize, forward, sample, detokenize"]
    C --> CTX["DynamicInferenceContext: in-flight batching + paged KV cache"]
    C --> MW["GPTInferenceWrapper: model + attention metadata"]
    MW --> M["Megatron model (TP/PP/EP as configured)"]
    C --> SMP["sampler: torch, FlashInfer, speculative"]
    SMP --> C
    EN -->|"finished requests"| API
    EN --> DIS["disaggregation: KV/state handoff prefill to decode"]
```

The same Megatron model, parallelism and kernels that train are used to generate, so there is no Hugging Face conversion and no numerical gap between training and rollout. The inference stack is the serving layer around that model.

## What this part does

**Inputs:** prompts (text, token ids, or multimodal data), `SamplingParams` (temperature, top-k, top-p, max tokens, stop words, seed), and an `InferenceConfig` (KV cache size, block size, max requests, CUDA graph settings).

**Outputs:** `DynamicInferenceRequest` objects with generated token ids and text, streamed or returned in batch order; optionally HTTP responses (OpenAI-compatible completions/chat with tool calling and reasoning parsers).

The stack, from top to bottom:

| Layer | Question it answers |
| - | - |
| API (`MegatronLLM`, `MegatronAsyncLLM`) | How does a user call it? |
| Shards (`InferenceShard`) | How are inference GPUs laid out? |
| Engine (`DynamicInferenceEngine`) | Which requests run in this step? |
| Controller (`TextGenerationController`) | What happens inside one step? |
| Context (`DynamicInferenceContext`) | Where do KV cache and batch state live? |
| Model wrapper (`GPTInferenceWrapper`) | How is the model called with that state? |
| Sampler | How is the next token chosen? |

## File map

| Path | What it is |
| - | - |
| `inference/README.md` | Short overview: MCore-native generation for RL rollouts, eval, debugging. |
| `apis/llm.py`, `apis/async_llm.py`, `apis/_llm_base.py` | `MegatronLLM` (sync), `MegatronAsyncLLM` (async), shared base; `generate()`, lifecycle, `serve()`. |
| `engines/dynamic/engine.py` | `DynamicInferenceEngine`: in-flight batching, composed from mixins (`EngineLoopMixin`, `RequestIntakeMixin`, `StepPostProcessingMixin`, `CoordinatorMixin`, `MultimodalRequestMixin`). |
| `engines/dynamic/loop.py` | `EngineLoopMixin`, `EngineState`, the async step loop. |
| `engines/static_engine.py` | `StaticInferenceEngine`: fixed batch and sequence length. |
| `engines/mcore_engine.py`, `engines/dynamic_engine.py`, `engine_factory.py` | Re-exports and `build_dynamic_inference_engine()`. |
| `contexts/base_context.py` | `BaseInferenceContext`: the interface the model sees. |
| `contexts/dynamic_context.py` (3000+ lines) | `DynamicInferenceContext`: request and token limits, block-level KV cache, prefix caching, Mamba slots, overflow errors. |
| `contexts/static_context.py` | `StaticInferenceContext`: one fixed batch. |
| `contexts/kv_block_allocator.py`, `mamba_slot_allocator.py` | Block and recurrent-state allocators. |
| `contexts/attention_context/` | Per-attention metadata: MHA, DSA, Mamba, FlashInfer DSA plans. |
| `contexts/mtp_metadata.py`, `moe_routing_replay.py`, `prefix_cache_registry.py` | MTP state, MoE routing replay, prefix cache bookkeeping. |
| `text_generation_controllers/text_generation_controller.py` (2500+ lines) | `TextGenerationController`: the per-step logic (prefill/decode, sampling, speculative verify, log probs). |
| `text_generation_controllers/vlm_text_generation_controller.py`, `encoder_decoder_text_generation_controller.py` | Multimodal and encoder-decoder variants. |
| `text_generation_controllers/mtp_controller_mixin.py` | Multi-token prediction / speculative decoding. |
| `sampling/base.py`, `torch_sampling.py`, `flashinfer_sampling.py`, `speculative.py` | The sampler implementations. |
| `shards.py`, `shards_spec.py` | `InferenceShard`, `InferenceShardSpec`: tp/pp/ep/expt_tp/dp per shard, `prefill`/`decode` role, rank windows. |
| `disaggregation/` | Prefill/decode separation: coordinator runtime, KV/state handoff, wire protocol, transfer backends. |
| `data_parallel_inference_coordinator/` | `coordinator.py`, `handlers.py`, `state.py`: route requests across DP replicas. |
| `text_generation_server/` | Flask server (`MegatronGenerate`, completions endpoint) and `run_mcore_engine.py`. |
| `model_inference_wrappers/` | `AbstractModelInferenceWrapper`, GPT, T5 and multimodal wrappers. |
| `moe/` | Inference MoE kernels: `fused_moe.py`, `vllm_fused_moe.py`, `flashinfer_mxfp8.py`, routing/permute helpers. |
| `quantization/mxfp8_*.py` | MXFP8 quantization helpers for inference. |
| `config.py` (1073 lines) | `InferenceConfig` and the media/prefix-cache enums. |
| `inference_request.py` (2134 lines) | `InferenceRequest`, `DynamicInferenceRequest`, `FinishedRequestRecord`, payload staging, snapshots. |

## How it works, step by step

### 1. Two engines

- **`StaticInferenceEngine`** (`engines/static_engine.py:40`) runs a fixed batch at a fixed sequence length. It is the simplest path and matches the classic `generate` loop.
- **`DynamicInferenceEngine`** (`engines/dynamic/engine.py:139`) allows requests of varying length to be **added, paused or removed at every step**. The only limits are `max_requests` and `max_tokens`. That is in-flight (continuous) batching.

The dynamic engine is a mixin composition: the loop (`loop.py`), request intake (`requests.py`), post-processing (`post_process.py`), coordinator communication (`coordinator.py`), and multimodal handling (`multimodal.py`). `EngineState` (`loop.py:50`) tracks running/paused/suspended, and `EngineSuspendedError` (`:65`) is raised when a step is attempted while suspended.

### 2. The context: paged KV cache and batch state

`DynamicInferenceContext` (`dynamic_context.py:363`) owns:
- **The KV cache buffer** of `buffer_size_gb` (or more with `unified_memory_level`), divided into blocks of `block_size_tokens` (256 by default, `config.py:521`) and assigned to requests by `KVBlockAllocator` (`kv_block_allocator.py:21`). This is paged attention, the same idea as vLLM's PagedAttention.
- **Request and token accounting:** `max_requests`, `max_tokens`, and error types for every overflow (`RequestOverflowError`, `TokenOverflowError`, `BlockOverflowError`, ...).
- **Prefix caching:** shared prompt blocks are matched (`PrefixMatch`, `:249`) and reused across requests, with an LRU clock and an eviction policy; the registry is `prefix_cache_registry.py`.
- **Recurrent state:** for Mamba/GDN layers, `MambaSlotAllocator` (`mamba_slot_allocator.py:29`) hands out slots.
- **Attention metadata:** per-layer structures in `attention_context/` (MHA, DSA with FlashInfer plans, Mamba).
- **MTP state:** draft KV planes and metadata (`mtp_metadata.py`).

It rejects context parallelism (`:412`), because dynamic inference feeds complete sequences to the attention kernel.

### 3. The controller: one step

`TextGenerationController` (`text_generation_controller.py:281`) is the "main sampling loop" between the engine and the model:

1. Tokenize or accept prompt tokens (`tokenize_prompt`, `:548`).
2. Set up the step's context (`_dynamic_step_context_init`, `:840`): which requests are active, their positions, the attention metadata.
3. Forward the model (`_dynamic_step_forward_logits`, `:945`) through `inference_wrapped_model`.
4. Sample (`_dynamic_step_sample_logits`, `:1275`, via `sample_from_logits`, `:649`).
5. For speculative decoding, verify the draft tokens (`_verify_speculative_tokens`, `:1134`) and rewind the KV cache for rejected ones (`_rewind_kv_cache`, `:1034`).
6. Update status (`update_generation_status`, `:747`): check EOS, stop words and max length.
7. Detokenize (`detokenize_generations`, `:596`).

The sampler is swappable: `TorchSampling` (pure torch), `FlashInferSampling` (fused kernel), and the speculative variants (`sampling/speculative.py`).

### 4. MoE and quantization in inference

MoE inference reuses the section 09 layer but swaps the expert path: `InferenceGroupedMLP` with `moe/` kernels (`fused_moe.py`, `vllm_fused_moe.py`, `flashinfer_mxfp8.py`). The dispatcher becomes an all-gather (`NCCLAllGatherDispatcher` or `NVLSAllGatherVDispatcher`), which is simpler than all-to-all for decode-sized batches. `moe_routing_replay.py` can replay routing decisions for determinism. MXFP8 weights are handled by `quantization/mxfp8_*`.

### 5. Shards: laying out inference over GPUs

`InferenceShardSpec` describes one shard as `tp × pp × dp` (with `ep` and `expt_tp`), optional `role` (`prefill` or `decode`), and `cp = 1`. `build_inference_pg_collections_for_shards()` (`shards.py:211`) partitions the global ranks into contiguous non-overlapping windows, one per shard, and builds each shard's `ProcessGroupCollection`. Every rank participates in the collective group creation; only members get a usable handle. This is how one job can run a training model and several inference shards with different layouts.

### 6. Disaggregation: prefill and decode on different GPUs

Prefill (prompt processing) is compute-bound; decode (token by token) is memory-bound. Disaggregated serving runs them on separate shards and hands the KV cache over. In `disaggregation/`:
- `DisaggDynamicInferenceEngine` (`engine.py`) extends the dynamic engine with the handoff behavior, and `StateHandoffDynamicInferenceEngine` is the control-plane-neutral variant.
- `inference_state_handoff.py` moves KV blocks and SSM state from the prefill worker to the decode worker.
- `handoff_wire_protocol.py`, `handoff_ownership.py`, `handoff_completion_tracker.py` define the protocol and who owns a request during the transfer.
- `kv_reshard.py`, `ssm_reshard.py` convert the state if the two shards have different layouts.
- `transfer_backends/` holds the transports (for example NVSHMEM or NIXL).
- `coordinator_*.py` and `decode_admission.py` schedule and admit work.

### 7. The DP coordinator and the server

When DP replicas serve inference, `data_parallel_inference_coordinator/` (`coordinator.py`, `handlers.py`, `state.py`) receives requests and routes them to replicas, balancing load and tracking state.

On top of that, `text_generation_server/text_generation_server.py` is a Flask app with a `/api` `MegatronGenerate` resource (prompts, tokens to generate, temperature, top-k, top-p) and a completions endpoint (`endpoints/completions.py`). `run_mcore_engine.py` builds the engine for the server. `MegatronLLM.serve()` (`apis/llm.py:178`) exposes an OpenAI-compatible server with chat templates, tool calling, reasoning parsers and streaming.

The Python API is small: `MegatronLLM.generate(prompts, sampling_params)` always returns a **list** of requests, even for one prompt (`llm.py:67`). `pause`, `unpause`, `suspend`, `resume` and `shutdown` control the engine; it is also a context manager.

### 8. Admission: can a request enter the batch?

`DynamicInferenceContext.check_availability()` (`dynamic_context.py:4014`) returns three independent booleans:

| Result | Condition |
| - | - |
| `request_can_be_added` | `total_request_count < max_requests` **and** no request is currently paused (`:4025`). |
| `request_tokens_can_be_added` | `active_token_count + effective_prefill_chunk_length <= max_tokens` (`:4056`). |
| `kv_cache_available` | The block allocator can supply the blocks the request still needs after its prefix match (`:4070`). |

For hybrid (Mamba/GDN) models there is a fourth condition: a free recurrent-state slot. The code explains why a free request row is not enough (`:4028`): with KV transfer, a prefill engine may still hold a finished handoff's slot until the decode peer reads it, and a decode engine reserves slots for incoming handoffs before those requests are admitted. A chunked-prefill request also keeps its slot between chunks while its row is hidden.

Prefix matching happens *before* admission (`_compute_prefix_match`, `:3877`): the request's precomputed block hashes are looked up in the registry, and only the blocks that are actually evictable (`ref_count == 0`) are counted as potential savings (`:4064`), so availability is not under-reported when another request already pinned them.

Every failure mode has its own exception: `RequestOverflowError`, `TokenOverflowError`, `MaxSequenceLengthOverflowError`, `PromptPreparationError`, `BlockOverflowError`, `ActiveRequestCountOverflowError`, `TensorStateDeallocatedError` (`:120`), all subclasses of `ContextOverflowError` with a serialization factory (`ContextErrorFactory`, `:192`) so they can cross the coordinator.

### 9. The block allocator

`KVBlockAllocator` (`kv_block_allocator.py:21`) manages the KV cache as pages:

- The free pool is a CPU **stack** of block ids (`block_bag = torch.arange(pool_size)`, `:77`), so allocation and release are O(1) and the bookkeeping stays off the GPU.
- `pool_size - 1` blocks are usable: one block is reserved as the dummy block (`dummy_block_idx`, `:74`).
- `paused_limit` blocks are reserved for paused requests (`:73`), which is why the request table keeps paused rows at the front and active rows after them (`paused_request_count` is the boundary).
- `block_generation` (`:82`) counts how many times each block has returned to the pool. Deferred work queued on behalf of a previous owner (for example the context's queued page zeroing, `_queue_kv_page_zeroing`, `:1391`) records the generation and is dropped if it changed, so it can never touch a block's next owner.
- Prefix-cached blocks are `retain`ed instead of released (`retain_memory_blocks`, `:223`), and `evict_lru_blocks` (`:387`) reclaims them when memory is short.
- The allocator also hosts the MoE routing-replay cache (`routing_replay`, `:85`), because replay data is naturally per-block.
- Page contents are zeroed lazily before reuse (`_zero_pending_kv_pages`, `:1410`), overlapping the zeroing with compute.

The per-request state lives in the context: `request_to_kv_block_ids`, `request_kv_block_counts` and the request table rows that the attention kernels read.

### 10. One dynamic step, in order

A step in the loop (`EngineLoopMixin`, `loop.py:117`) moves through these phases:

1. **Intake and preparation.** `can_prepare_requests()` / `prepare_requests()` (`dynamic_context.py:4967`, `:4989`) admit new requests (possibly a chunk of a long prompt) while capacity allows.
2. **Attention state.** `initialize_attention_state()` (`:3094`) computes the batch dimensions (`active_token_count`, `num_prefill_requests`, `num_decode_requests`), selects a CUDA graph shape if one matches (`CUDAGraphBatchDimensionBuilder.match_graph_config`, `:3151`), fills the per-layer attention metadata (MHA, DSA, Mamba), and transfers the CPU bookkeeping to the GPU. Deferred Mamba zeroing/restore kernels are launched first so they overlap with the CPU work (`:3121`).
3. **Forward.** The controller calls the wrapped model (`_dynamic_step_forward_logits`, `text_generation_controller.py:945`); the model sees only `BaseInferenceContext` (`base_context.py`), not the engine.
4. **Sample and verify.** `_dynamic_step_sample_logits` (`:1275`) samples; with speculative decoding, `_verify_speculative_tokens` (`:1134`) checks the drafts against the target distribution and `_rewind_kv_cache` (`:1034`) discards the rejected tokens' KV entries.
5. **Update.** `update_requests(active_requests_mask)` (`dynamic_context.py:5222`) appends the sampled tokens, allocates the new blocks, releases finished requests, resumes paused ones, and returns the new active mask plus the finished ids.
6. **Post-process.** The controller detokenizes, applies stop words and EOS (`update_generation_status`, `:747`), and the engine hands finished requests to the coordinator or the caller.

Chunked prefill is a special case: at most one request is prefill-chunked at a time (`chunked_prefill_request_id`, `get_index_of_chunked_prefill_request`, `:4565`), which keeps its row hidden between chunks without losing its state.

### 11. CUDA graphs in inference

Inference graphs are per-shape: at capture time the engine creates dummy requests for each batch dimension it wants to cover (`add_dummy_requests_for_cudagraph_capture`, `:2938`) and captures the step. At run time `match_graph_config()` (`:3151`) finds a captured graph that fits the current batch, padding to it if needed, and `using_cuda_graph_this_step()` (`:2267`) decides whether to replay.

The shapes are not independent across EP ranks. When expert parallelism is on, a rank's decode graph was captured under a token bound, and the code notes that "a decode-only rank must not replay one while another EP rank is prefilling" (`:3169`): the EP group synchronizes so all ranks agree on whether the step is decode-only (`_ep_decode_only`) and adjusts the dimensions accordingly (`InferenceBatchDimensions.adjust_batch_dims_for_expert_parallelism`). Otherwise a rank could replay a decode graph while its peers run prefill, and the expert all-to-all shapes would disagree.

`inference_cuda_graph_scope` (`layer` or `block`) selects how much of the model one graph covers, and the THD/attention metadata capacity is fixed for the same static-shape reasons as in training (§13).

### 12. Sampling and speculative decoding

`TorchSampling` (`torch_sampling.py:19`) is the reference sampler: it modifies logits for top-k (`_modify_logits_for_top_k_filtering`, `:41`) and top-p (`_modify_logits_for_top_p_filtering`, `:47`) filtering, then draws from the filtered distribution, with greedy selection when temperature is zero (`_greedy_logits`, `:31`). It also has a log-probability kernel (`log_probs_kernel`, `:176`) and a sampling kernel (`sample_kernel`, `:224`). `FlashInferSampling` runs the same job as a fused kernel.

Speculative decoding adds draft tokens that the target model verifies. `chain_speculative_sampling_torch()` (`speculative.py:35`) implements the chain rule: a draft token is accepted with probability `min(1, p_target / p_draft)` and otherwise replaced by a sample from the residual distribution, which keeps the output distribution exactly the target's. In Megatron the drafts come from the MTP heads (`MTPControllerMixin`), and `_prepare_speculative_tokens_for_next_forward_pass` (`text_generation_controller.py:1241`) feeds the next round. `num_speculative_tokens` must be smaller than `block_size_tokens` (`dynamic_context.py:513`), so a speculative step never spans more than one KV block.

### 13. Prefix caching

When `enable_prefix_caching` is on, the prompt's KV blocks are content-addressed and shared across requests:

- Each request has precomputed block hashes, and `_find_kv_match_count()` (`dynamic_context.py:4075`) walks them against the `PrefixCacheRegistry` (`prefix_cache_registry.py:6`) until the first miss.
- The registry maps hash lists to block ids (`register_kv`, `:56`), tracks ref counts, and evicts by policy (`evict_kv`, `:62`). An LRU clock (`prefix_cache_lru_clock`, `:448`) plus a TTL (`prefix_cache_ttl_seconds`) control how long entries survive.
- Matched blocks are pinned on admission, so they cannot be evicted while a request uses them.
- The savings are counted separately: `prefix_cache_prefill_computed_tokens` versus `prefix_cache_prefill_skipped_tokens` (`:458`). A high skipped fraction means the hit rate is real and any latency growth is attention over a long context, not re-prefill.
- Mamba/GDN state has its own prefix cache (`register_mamba`, `:110`), and it is disabled on a decode shard in disaggregated mode, because decode imports each handoff straight into live SSM state instead of restoring a cached one (`dynamic_context.py:433`).
- The allocator notifies observers when blocks are deregistered (`add_blocks_deregistered_observer`, `kv_block_allocator.py:359`), so the registry stays consistent when a block is reclaimed.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `InferenceConfig` | `config.py:505` | `block_size_tokens` (256), `buffer_size_gb` (20), `max_requests`, `max_tokens`, `max_sequence_length` (2560), `num_cuda_graphs`, `cuda_graph_all_prefills`, `unified_memory_level`, `enable_prefix_caching`, `num_speculative_tokens`, `pg_collection`. |
| `DynamicInferenceContext` | `dynamic_context.py:363` | KV block table, request table, token accounting, prefix-cache clock and hit counters, Mamba slots, attention metadata. |
| `DynamicInferenceEngine` | `engines/dynamic/engine.py:139` | `controller`, `context`, `num_speculative_tokens`, `enable_chunked_prefill`, `unified_memory_level`, `metrics_writer`. |
| `TextGenerationController` | `text_generation_controller.py:281` | `inference_wrapped_model`, `tokenizer`, `sampling_rng`, `vocab_size`, `num_mtp_depths`, `pp_group`, `dp_group`. |
| `InferenceRequest` / `DynamicInferenceRequest` | `inference_request.py:787` / `:1021` | `request_id`, `prompt`, `sampling_params`, `prompt_tokens`, `generated_tokens`, status, timing events. |
| `InferenceShard` | `shards.py:184` | `spec`, `rank_offset`, `world_size`, `pg_collection`, `process_group`. |
| `MegatronLLM` | `apis/llm.py:20` | model, tokenizer, config, coordinator mode, engine handle. |

## Pseudocode

```python
# high-level
llm = MegatronLLM(model=model, tokenizer=tokenizer, inference_config=cfg)
results = llm.generate(["hello", "world"], SamplingParams(temperature=0.8, top_p=0.95, max_new_tokens=128))
for r in results:
    print(r.generated_text)

# inside one dynamic engine step
def step():
    active = context.active_requests()                 # in-flight batching
    for req in intake.new_requests():                  # add at any step
        context.add_request(req)
    if active:
        prepared = controller.prepare(active)           # tokenize, positions, metadata
        logits = controller.forward(prepared)           # model on this TP/PP/EP shard
        next_tokens = sampler(logits, prepared.sampling_params)
        for req, tok in zip(active, next_tokens):
            req.append(tok, kv_blocks=context.blocks_of(req))
            if req.is_finished():                     # EOS, stop word, max len
                context.remove(req)
                enqueue_for_return(req)
    # optional: stream finished requests to the coordinator or client

# disaggregated
prefill_shard: compute KV for the prompt, then handoff KV blocks to decode_shard
decode_shard: import KV, continue generation token by token
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--inference-batch-size`, `--max-tokens-to-generate` | engine | Static limits. |
| `--inference-buffer-size-gb`, `--inference-block-size-tokens` | `InferenceConfig` | KV cache size and page size. |
| `--inference-max-requests`, `--inference-max-seq-length` | `InferenceConfig` | Request and sequence limits. |
| `--inference-unified-memory-level` | `InferenceConfig` | Use CUDA unified memory for the KV cache. |
| `--enable-prefix-caching`, `--prefix-caching-eviction-policy` | `InferenceConfig` | Prompt block reuse. |
| `--num-speculative-tokens` / MTP flags | `InferenceConfig`, `mtp_controller_mixin` | Speculative decoding depth. |
| `--inference-cuda-graph-*` / `--num-cuda-graphs` | `InferenceConfig` | Decode graph capture. |
| `--inference-shard-specs`, `--disaggregation-*` | `shards.py`, `disaggregation/` | Layout and prefill/decode split. |
| `--temperature`, `--top-k`, `--top-p`, `--seed` | `SamplingParams` | Per-request sampling. |
| `--inference-sampling-seed`, `--offset-sampling-seed-by-dp-rank` | `InferenceConfig` | Global sampling RNG. |

## How it connects

- **Gets from §02:** TP/PP/EP/DP groups of each inference shard (`InferenceShardSpec` → `ProcessGroupCollection`).
- **Gets from §07/§08:** the model and its attention variants (MLA latents, DSA metadata) are the same modules as in training.
- **Gets from §09:** MoE inference kernels and the all-gather dispatcher.
- **Gets from §13:** inference CUDA graphs (`inference_cuda_graph_scope`) and KV memory management.
- **Gets from §12:** weight loading and refit/resharding from a training layout into an inference layout.
- **Gives to §15:** RL rollouts call `generate()` on this engine, and the refit step pushes updated weights in.

## Not confirmed

- I did not run the inference engine. The flow is read from the code and the README.
- The engine has many modes (direct vs coordinator, static vs dynamic, chunked prefill, async scheduling, disaggregated). I described the dynamic main path, not every branch.
- Exact kernel choices (FlashInfer, vLLM, torch) depend on installed packages; the code has fallbacks I did not trace.
- Disaggregation transfer backends depend on optional libraries (NVSHMEM, NIXL); I read the interface, not each transport.
