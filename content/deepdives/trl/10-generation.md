# 10. Generation: vLLM, the client and the weight transfer

> Scope: `trl/generation/`, `trl/scripts/vllm_serve.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph TRAIN["training process"]
        T["policy model (possibly FSDP / DeepSpeed / PEFT)"]
        VG["VLLMGeneration: sync_weights, generate, sleep"]
    end
    subgraph COLOC["colocate mode: same process, same GPUs"]
        LLM["vLLM LLM engine, sleep level 2 between rollouts"]
    end
    subgraph SERVER["server mode: separate process / machine"]
        VC["VLLMClient over HTTP"]
        S["vLLM server (trl vllm-serve) + WeightTransferClient over NCCL"]
    end
    T -->|"weights"| VG
    VG -->|"in-process weight update"| LLM
    VG -->|"HTTP generate + image features"| VC
    VC --> S
    T -->|"NCCL weight stream"| S
    LLM -->|"completion ids + logprobs + sampling mask"| VG
    S -->|"completion ids + logprobs"| VC
```

TRL has two ways to generate with vLLM. In **colocate** mode, vLLM runs in the same process as training, on the same GPUs, and is put to sleep between rollouts to give the memory back to the optimizer. In **server** mode, vLLM runs in a separate process (possibly on another machine), training sends it weights over NCCL and prompts over HTTP. The generation module is the glue for both.

## What this part does

It provides:

- `VLLMGeneration`: the object a trainer calls (`generate`, `sync_weights`, `sleep`);
- `VLLMClient`: the HTTP + NCCL client of a vLLM server;
- `AsyncVLLMClient` and `WeightTransferClient`: the async variants used by `AsyncGRPOTrainer`;
- `trl vllm-serve`: the command that starts the server side.

Input: tokenized prompts (and images), plus a training model whose weights must reach the inference engine.
Output: completion token ids, per-token log-probs of the sampled tokens, and optionally the sampling mask (which candidate set each token was sampled from).

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/generation/vllm_generation.py` | 909 | `VLLMGeneration`: engine setup, weight sync, `generate`, `sleep`. |
| `trl/generation/vllm_client.py` | 977 | `VLLMClient`: HTTP calls (`generate`, `chat`, `image_features`, weight update endpoints) and the NCCL communicator. |
| `trl/generation/async_vllm_client.py` | 180 | `AsyncVLLMClient`: async HTTP version. |
| `trl/generation/weight_transfer.py` | 204 | `WeightTransferClient`: streams weights to the server over NCCL on a daemon thread. |
| `trl/generation/__init__.py` | 25 | Lazy exports. |
| `trl/scripts/vllm_serve.py` | - | The `vllm-serve` entrypoint: launches the vLLM server with the weight-update endpoints. |

## How it works, step by step

### 1. Colocate mode

`VLLMGeneration.__init__` (mode `colocate`):

- `tensor_parallel_size` must divide the world size; TP subgroups are created with `torch.distributed.new_subgroups_by_enumeration`;
- `RANK`, `LOCAL_RANK`, `WORLD_SIZE` are set in the environment, `ensure_master_addr_port()` avoids rendezvous collisions between concurrent runs;
- in-flight 8-bit quantization is rejected (vLLM cannot load those weights from the sync path);
- a quantized checkpoint is rejected too: vLLM would build a quantized engine, but the sync sends unquantized weights;
- the engine is `vllm.LLM(model=name_or_path, tensor_parallel_size, gpu_memory_utilization, max_model_len, max_num_seqs, enable_sleep_mode, distributed_executor_backend="external_launcher", seed=process_index // tp_size, logprobs_mode="processed_logprobs", ...)`, with `max_num_batched_tokens=min(4096, max_num_seqs * max_model_len)`;
- version-gated extras: `return_sampling_mask` (vLLM ≥ 0.28), `enable_extensible_kv_cache=False` (≥ 0.34: the extensible KV cache keeps a torch allocator cap that would starve the trainer after sleep), `weight_transfer_config={"backend": "inproc"}` and `init_weight_transfer_engine` (≥ 0.36);
- with sleep mode, `llm.sleep(level=2)` right after init.

Sleep level 2 discards the weights and the KV cache. `_llm_weights_sleeping` / `_llm_kv_cache_sleeping` track what must be restored before the next generation.

### 2. Weight sync

`sync_weights()` streams the trainer's parameters into vLLM:

- **Which parameters:** `_iter_named_params` walks the model. FSDP1 uses a post-order traversal with `summon_full_params`; FSDP2 and PEFT have their own handling; DeepSpeed ZeRO-3 gathers the shards; LoRA deltas are merged into the base weights (`_merge_lora`) because vLLM holds one merged tensor. Parameter names are fixed up for vLLM (`_checkpoint_wrapped_module.` removed, and other prefixes).
- **Colocate:** with vLLM ≥ 0.36, `start_weight_update()` / `update_weights({"update_info": {"weights": ...}})` / `finish_weight_update()`. Older versions go through `model_runner.reload_weights(..., is_checkpoint_format=True)` so the load hooks re-apply kernel-format conversions.
- **Server:** the parameter metadata (name, dtype, shape) is collected once and sent first; then the main process pushes tensors while other ranks take part in the gather collectives.

After the update the prefix cache and the encoder cache are reset.

If the model is a PEFT model, only LoRA adapters without `lora_bias` are supported (the sync sends merged weights), and the tied-embedding case raises if PEFT trains separate copies of the input and output embeddings without `ensure_weight_tying=True`.

### 3. `generate`

Signature: `generate(prompts: list[list[int]], images, num_generations, profiler=None)`.

**Colocate:**
- wake the weights if sleeping (and re-sync), wake the KV cache if sleeping;
- for TP > 1, gather prompts and images across the TP group;
- build `vllm_prompts = [{"prompt_token_ids": ids, "multi_modal_data": {"image": ...}}]`;
- with PEFT and TP > 1, a barrier before generation: a known NCCL race with vLLM's TP collectives (issue #3671);
- `llm.generate(...)` with `SamplingParams(n=1, repetition_penalty, temperature, top_p, top_k, min_p, max_tokens, logprobs, ...)`, plus `structured_outputs` (a regex or a dict);
- `extract_logprobs` sorts each token's candidates by rank, returns logprobs and token ids, NaN → `None`;
- TP slicing keeps each rank's share.

**Server:**
- gather prompts, images and per-rank prompt counts;
- on the main process: take one prompt per group (`[::num_generations]`), process images through `vllm_client.image_features` and place the features on the right image-token runs (`_place_features`), call `vllm_client.generate(prompts, features, n=num_generations, ...)`;
- broadcast the payload to all ranks, duplicate prompt ids per generation, slice each rank's share.

Both modes return `(prompt_ids, completion_ids, logprobs, logprob_token_ids, sampling_mask)`.

```mermaid
sequenceDiagram
    participant T as trainer
    participant V as VLLMGeneration
    participant E as vLLM engine
    participant C as VLLMClient
    T->>V: sync_weights() when the step changed
    V->>E: start, update and finish the weight update
    T->>V: generate(prompts, images, num_generations)
    V->>V: wake weights and KV cache if sleeping
    V->>E: llm.generate(SamplingParams)
    E-->>V: outputs with logprobs
    V->>V: extract_logprobs, sort by rank, TP slice
    V-->>T: prompt ids, completion ids, logprobs, token ids, sampling mask
    Note over T,C: server mode sends the same call through VLLMClient instead
    T->>V: sleep() after the rollout
    V->>E: llm.sleep(level=2)
```

### 4. Sleep

`sleep()` puts the colocate engine back to sleep (`level=2`) when a rollout is done. The engine stays awake across the turns of a multi-turn rollout, so that the turns share the weights and the prefix cache.

### 5. The client

`VLLMClient(base_url, host, port, group_port, connection_timeout)` is a `requests.Session` with retries (5 total, 2s exponential backoff, retrying 500/502/503), a connection pool matching the generation concurrency, and a server check at construction:

- `generate(...)`: POST the prompts and sampling params, returns prompt ids, completion ids, logprobs, token ids, sampling mask;
- `chat(...)`: chat completions;
- `image_features(...)`: runs the multimodal processing on the server;
- `get_sequence_logprobs(...)`: score given sequences (used to re-score completions);
- `init_communicator(device)`, `update_named_param(s)`, `update_model_params(model)`, `reset_prefix_cache`, `reset_encoder_cache`, `close_communicator`: the weight-update side, over NCCL.

`AsyncVLLMClient` is the same over `aiohttp` for the async trainer. `WeightTransferClient` sends weights over NCCL from a daemon thread while the HTTP request stays on the main thread, because NCCL has no timeout and cannot be interrupted: a failure surfaces as an HTTP error instead of a hang. It also warns when the server dtype differs from the training dtype (the gap biases the importance ratio).

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `VLLMGeneration` | `vllm_generation.py` | `mode`, `llm` (colocate), `vllm_client` (server), `tensor_parallel_size`, `generation_kwargs`, `logprobs`, `return_sampling_mask`, `_llm_weights_sleeping`, `_llm_kv_cache_sleeping`, `_weight_metadata` |
| `VLLMClient` | `vllm_client.py` | `base_url`, `group_port`, `communicator`, `model`, `session`, `_preserved` |
| `WeightTransferClient` | `weight_transfer.py` | `vllm`, `weight_update_info`, `compute_dtype`, `model_update_group`, `_sent`, `_update_info` |
| generate return | `vllm_generation.py` | `prompt_ids`, `completion_ids`, `logprobs`, `logprob_token_ids`, `sampling_mask` |

## Pseudocode

```python
def generate(self, prompts, images, num_generations):
    if self.mode == "colocate":
        if weights_sleeping: self.sync_weights()
        if kv_sleeping: self.llm.wake_up(tags=["kv_cache"])
        all_prompts, all_images = maybe_gather_tp(prompts, images)
        outs = self.llm.generate(to_vllm_inputs(all_prompts, all_images), SamplingParams(n=1, ...))
        return extract_logprobs(outs) sliced_to_this_rank

    all_prompts = gather_object(prompts)
    payload = None
    if is_main:
        features = self.vllm_client.image_features(all_images[::num_generations])
        payload = self.vllm_client.generate(all_prompts[::num_generations], features,
                                            n=num_generations, ...)
    broadcast(payload)
    return slice_this_rank(payload)
```

## Knobs

| Knob | Meaning |
| - | - |
| `vllm_mode` | `colocate` or `server`. |
| `vllm_tensor_parallel_size` | TP size of the inference engine. |
| `vllm_gpu_memory_utilization` | Fraction of GPU memory vLLM may use. |
| `vllm_max_model_length` | Context length of the engine. |
| `vllm_enable_sleep_mode` | Release weights and KV cache between rollouts (colocate). |
| `vllm_importance_sampling_correction` | Correct the train/inference log-prob mismatch (§07). |
| `return_sampling_mask` | Ask vLLM for the candidate set of each sampled token. |
| `structured_outputs_regex` | Constrain generation. |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` | Sampling. |
| `generation_kwargs` | Raw vLLM sampling parameters. |

## How it connects

- **From §01:** `vllm-serve` starts the server; `grpo` / `rloo` / `distillation` pass the vLLM flags.
- **From §02:** `profiling_context`, distributed helpers.
- **To §07, §08:** the trainers call `VLLMGeneration.generate` and `sync_weights`.
- **To §11:** `AsyncGRPO` uses `AsyncVLLMClient` and `WeightTransferClient` for its rollout workers.
- **With §15:** the memory dance (sleep mode, allocator caps, activation offload) is what makes a colocated trainer fit on one GPU set.

## Not confirmed

- (not confirmed) The exact vLLM version range supported. The code gates features on 0.28, 0.32, 0.34, 0.35 and 0.36, and the package minimum was not read.
- (not confirmed) Whether the server-mode broadcast path and the colocate TP slicing produce identical token order in every edge case (different prompt counts per rank, multi-turn regeneration). The code handles it with gathered counts; this guide did not trace it with a run.
- The `_DEFAULT_GENERATION_CONCURRENCY` value used for the HTTP pool. (not confirmed) It is defined elsewhere in the client.
