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
