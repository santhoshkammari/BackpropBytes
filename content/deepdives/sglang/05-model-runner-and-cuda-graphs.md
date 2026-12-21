# 05. Model runner and CUDA graphs

> Scope: `python/sglang/srt/model_executor/` (`model_runner.py`, `forward_batch_info.py`, `forward_mode.py`, `cuda_graph_config.py`, `runner/`, `runner_backend/`, `model_runner_components/`, `input_buffers.py`, `graph_memory_usage.py`). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["ScheduleBatch from the scheduler"] --> B["ForwardBatch.init_new: CPU metadata to GPU tensors"]
  B --> C{"ForwardMode: decode or extend?"}
  C -->|"decode"| D{"DecodeCudaGraphRunner.can_run_graph?"}
  D -->|"yes"| E["Pad to a captured bucket, copy inputs, replay graph"]
  D -->|"no"| F["EagerRunner: eager forward"]
  C -->|"extend"| G{"PrefillCudaGraphRunner.can_run_graph?"}
  G -->|"yes"| H["Piecewise prefill graph replay"]
  G -->|"no"| F
  E --> I["LogitsProcessor: logits, logprobs"]
  F --> I
  H --> I
  I --> J["Sampler in the scheduler: next tokens"]
  K["CudaGraphConfig: per-phase backend and batch sizes"] --> D
  K --> G
```

The model runner is the layer between scheduling and the GPU. It turns a high-level batch into exactly the tensors the model expects, and it chooses between three execution paths: an eager forward, a replayed decode CUDA graph, or a replayed piecewise prefill graph.

## What this part does

- **In:** a `ScheduleBatch` (CPU-side request objects, token ids, KV slot ids, sampling metadata) plus pipeline-parallel proxy tensors when PP is on.
- **Out:** `ModelRunnerOutput` with `LogitsProcessorOutput` (logits, logprobs, hidden states when requested), and flags such as `can_run_graph`.
- **Why it exists:** kernel launch overhead dominates small decode steps. A CUDA graph records a whole launch sequence once and replays it with a single call. The runner's job is to make an arbitrary batch look like one of a small set of captured shapes, safely copy its inputs into static buffers, and replay.

## File map

| Path | One line |
| - | - |
| `model_executor/model_runner.py` | `ModelRunner` (3,000+ lines): init, memory pools, attention backends, graph init, `forward`, `_forward_raw`, `sample`, EPLB/elastic hooks. |
| `model_executor/forward_batch_info.py` | `ForwardBatch`: every tensor and flag of one forward. |
| `model_executor/forward_mode.py` | `ForwardMode`: `EXTEND`, `DECODE`, `MIXED`, `IDLE`, `TARGET_VERIFY`, `DRAFT_EXTEND_V2`, `PREBUILT`, `DLLM_EXTEND`; `CaptureHiddenMode`. |
| `model_executor/cuda_graph_config.py` | Per-phase (`decode`, `prefill`) graph config: backend choice, captured batch sizes, `default_cuda_graph_config()`. |
| `model_executor/runner/base_runner.py` | Common runner base. |
| `model_executor/runner/eager_runner.py` | Eager execution path. |
| `model_executor/runner/base_cuda_graph_runner.py` | Capture/replay scaffolding, `get_batch_sizes_to_capture`, bucket padding. |
| `model_executor/runner/decode_cuda_graph_runner.py` | Decode graph: per-shape capture, input staging, `can_run_graph`, `execute`. |
| `model_executor/runner/prefill_cuda_graph_runner.py` | Piecewise/chunked prefill graph: prefix chunks, shape keys, DCP metadata, replay conditions. |
| `model_executor/runner_backend/` | Capture mechanics per backend: `full_cuda_graph_backend.py`, `breakable_cuda_graph_backend.py`, `tc_piecewise_cuda_graph_backend.py`. |
| `model_executor/model_runner_components/` | `attention_backend_setup.py`, `cuda_graph_setup.py`, `kv_pool_runtime.py`, `layer_setup.py`, `moe_ep_setup.py`, `weight_updater.py`, and more. |
| `model_executor/input_buffers.py` | Static input tensors reused by graph replay. |
| `model_executor/graph_memory_usage.py` | How much memory the captured graphs hold. |

## How it works, step by step

### 1. From `ScheduleBatch` to `ForwardBatch`

`ScheduleBatch` is CPU-heavy and lives in the scheduler. `ForwardBatch` is the GPU-facing form. `ForwardBatch.init_new` copies or aliases the batch's tensors and fills the model-specific fields:

- core: `forward_mode`, `batch_size`, `input_ids`, `req_pool_indices`, `seq_lens`, `out_cache_loc`, `seq_lens_sum`;
- KV: `iteration_ids` (this iteration's KV ids translated once per sub-pool), `out_cache_loc_virtual`, mamba track indices and masks;
- embeddings: `input_embeds`, `replace_embeds` / `replace_positions`;
- attention: per-backend metadata, encoder lengths for encoder-decoder models, `is_extend_in_batch` for DP attention;
- speculative: `spec_algorithm`, `SpecInput` fields;
- logging: `return_logprob`, `dimensions`, `return_pooled_hidden_states`.

The header comment of `forward_batch_info.py` states the split plainly: `ScheduleBatch` is managed by the scheduler and mostly CPU; `ForwardBatch` is managed by the runner and mostly GPU tensors.

### 2. `ForwardMode`

`ForwardMode` is an `IntEnum`, so it is cheap to pass around and compare:

| Mode | Meaning |
| - | - |
| `EXTEND` | Prefill, possibly with a cached prefix. |
| `DECODE` | One token per running request. |
| `MIXED` | Chunked prefill where decode rows ride along. |
| `IDLE` | No work for this rank (DP attention padding). |
| `TARGET_VERIFY` | Verify speculative draft tokens in the target model. |
| `DRAFT_EXTEND_V2` | Extend the draft model. |
| `PREBUILT` | Decode worker whose KV is already transferred (PD). |
| `DLLM_EXTEND` | Diffusion LLM extend. |

`is_extend()` deliberately includes `MIXED`, `TARGET_VERIFY` and `DLLM_EXTEND`, because they all share the extend attention path.

### 3. `ModelRunner.forward`

`forward` (line 2268) wraps the real work in observability and safety:

- reject a model flagged `_weights_invalid_error`;
- increment `forward_pass_id`;
- `_reset_new_request_rows()` on the forward stream, outside any graph, so a reused request row is reset after the previous request's last forward;
- open an NVTX step span, a KV-canary context, an expert-distribution recorder region, and the forward context;
- call `_forward_raw`;
- after it: capture routed experts and indexer top-k, record the KV weight version, advance EPLB counters, step the debugger.

### 4. `_forward_raw`: the three paths

Line 2455.

```python
def _forward_raw(self, forward_batch, pp_proxy_tensors):
    with forward_context(...):
        can_run_graph = (
            mode_check() and decode_cuda_graph_runner
            and decode_cuda_graph_runner.can_run_graph(forward_batch)
        )
        if can_run_graph:
            return decode_cuda_graph_runner.execute(forward_batch, pp_proxy_tensors)

        prepare_eager_forward_batch(forward_batch)        # DP/MLP-sync padding
        maybe_execute_deferred_mamba_cow_and_clear(forward_batch)

        if is_extend(...) and prefill_cuda_graph_runner.can_run_graph(forward_batch):
            ret = prefill_cuda_graph_runner.execute(forward_batch, **kwargs)
        else:
            ret = eager_runner.execute(forward_batch, pp_proxy_tensors)
        return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)
```

The decode graph is checked first because it is the common case and the cheapest to replay. The prefill graph is used only if the batch is an extend shape that was captured and the extra conditions pass: pooled positions allowed, context parallel allowed. Otherwise everything runs eagerly.

### 5. Capture: how the graph buckets are chosen

`get_batch_sizes_to_capture` (`base_cuda_graph_runner.py`, line 76):

1. Start from `cuda_graph_config.decode.bs` (the configured list, e.g. `[1,2,4,8,...,256]`).
2. Clamp to `req_to_token_pool.size` (the real maximum number of requests).
3. Filter by alignment: batch size × request width must be a multiple of the attention TP/CP width, with special cases for DeepSeek DSA and two-batch overlap.
4. Optionally keep a `compile_bs` subset for `torch.compile`.

At capture time, for each bucket the runner builds a dummy `ForwardBatch` of exactly that size, runs one real forward into static buffers, and records the launches. At replay time, `_pad_to_bucket(raw_size)` rounds the live batch up to the nearest captured size, the real inputs are copied into the static buffers, and the graph is replayed. Padding rows are harmless: they are dummy requests with valid but unused KV rows.

This is why `can_run_graph` is a real predicate and not a formality: the batch must be a decode/verify shape the runner captured, with compatible attention metadata, LoRA variant, logits variant and DP layout.

### 6. Decode graph details

`DecodeCudaGraphRunner` (`runner/decode_cuda_graph_runner.py`, line 261) is the largest runner. Beyond the basics it handles:

- **variants per shape:** attention variant, logits variant, LoRA variant. A shape may need several graphs if these differ, and `_make_graph_key` builds the key.
- **ragged verify:** for speculative decoding, the verify batch is ragged (each request proposes a different number of tokens). `_build_ragged_verify_token_buckets` and `_capture_ragged_verify_layout` capture layouts for those shapes, with `_forward_is_dp_local` deciding whether the rows are DP-local.
- **input staging:** `load_batch` (line 1713) copies `input_ids`, positions, seq lens, KV indices and sampling metadata into static slots, and `_copy_replay_inputs` handles aliasing.
- **output slicing:** `_process_output_after_replay` trims the padded rows back to the real batch.
- **metadata glue:** `_init_replay_attn_metadata` re-initializes attention metadata outside the graph when the backend needs it.

### 7. Prefill graph details

`PrefillCudaGraphRunner` (`runner/prefill_cuda_graph_runner.py`, line 450) is a **piecewise** graph. A prefill can have a long cached prefix plus a chunk of new tokens, so the shape is not just a token count. The runner:

- splits the batch into prefix chunks (`_select_prefix_capture_chunks`, `_ChunkedPrefixCaptureBuffers`, `_prepare_chunked_prefix_capture`);
- keys shapes by `ShapeKey` (`_shape_key`), which includes the token count and the chunk structure;
- plans DCP metadata (`_plan_dcp_metadata`) and forward metadata (`_prepare_forward_metadata_for_replay`);
- decides `can_replay_locally` / `can_replay_dp_padding`, so a replay never silently changes semantics;
- supports an "eager prefill tail" (`_uses_eager_prefill_tail`) when the tail cannot be captured.

### 8. Backends

`runner_backend/` separates *what* to capture from *how*:

- `full_cuda_graph_backend.py`: capture the whole forward as one graph.
- `breakable_cuda_graph_backend.py` / `base_breakable_graph_backend.py`: capture in pieces with break points, so attention metadata or collectives can run between them.
- `tc_piecewise_cuda_graph_backend.py`: piecewise capture for the prefill path.

`CudaGraphConfig` (`cuda_graph_config.py`) is per phase: `PhaseConfig` holds a backend name and a batch-size list, `Backend` and `Phase` enumerate the choices, and `default_cuda_graph_config()` gives the defaults.

### 9. Where sampling happens

`ModelRunner.sample` (line 2568) and `compute_logprobs_only` (line 2612) are called by the scheduler's sampling code (§08). The runner produces logits; the sampler turns them into tokens. The graph captures the logits computation, not the sampling decision, which keeps sampling free to change per request.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `ForwardBatch` | `forward_batch_info.py` | `forward_mode`, `batch_size`, `input_ids`, `req_pool_indices`, `seq_lens`, `out_cache_loc`, `iteration_ids`, `seq_lens_sum`, mamba track fields, `input_embeds`, `spec_algorithm`, `is_extend_in_batch`, `can_run_decode_cuda_graph`, `global_forward_mode`. |
| `ForwardMode` | `forward_mode.py` | The eight modes above. |
| `ModelRunnerOutput` | `model_runner.py` | `logits_output`, `can_run_graph`, `expert_distribution_metrics`, `routed_experts_output`, `indexer_topk_output`, `kv_weight_version_record`. |
| `CudaGraphConfig` / `PhaseConfig` | `cuda_graph_config.py` | Per-phase backend and batch sizes. |
| `DecodeCudaGraphRunner` | `runner/decode_cuda_graph_runner.py` | Captured graphs by `(bs, variant)`, static input buffers, attention metadata glue, `bs` of the current replay. |
| `PrefillCudaGraphRunner` | `runner/prefill_cuda_graph_runner.py` | Captured prefix-chunk shapes, `ShapeKey`, DCP plan, replay predicates. |
| `SamplingPrewarmResult` | `model_runner.py` | What the sampling prewarm compiled, so the first request does not pay it. |

## Pseudocode

Decode graph replay, simplified:

```python
def can_run_graph(self, fb):
    return (
        fb.forward_mode.is_decode_or_idle()
        and self.bs >= fb.batch_size
        and fb.spec_info is None or self.supports_spec(fb)
        and lora_variant(fb) in self.captured_lora_variants
    )

def execute(self, fb, pp_proxy_tensors):
    key = (self._pad_to_bucket(fb.batch_size), attention_variant(fb), logits_variant(fb), lora_variant(fb))
    graph = self.graphs[key]
    self.load_batch(fb)                       # copy into static buffers
    self._init_replay_attn_metadata(fb)
    with torch.cuda.graph(graph):
        graph.replay()
    return self._process_output_after_replay(graph.output, fb)
```

Capture, simplified:

```python
def capture(self):
    for bs in get_batch_sizes_to_capture(self.model_runner):
        dummy = self.capture_prepare(bs)      # dummy ForwardBatch of exactly bs
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.model_forward(dummy)        # real forward, recorded once
        self.graphs[bs] = graph
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--disable-cuda-graph` | `CudaGraphConfig` | Turn graphs off; everything eager. |
| `--cuda-graph-max-bs`, `--cuda-graph-bs` | `CudaGraphConfig.decode.bs` | Captured decode batch sizes. |
| `--cuda-graph-backend` (`full`, `breakable`, ...) | `cuda_graph_config.py` | Capture mechanics. |
| `--enable-torch-compile`, `--torch-compile-max-bs` | `get_batch_sizes_to_capture` | Compile part of the graph path. |
| `--enable-piecewise-cuda-graph` (prefill) | `PrefillCudaGraphRunner` | Use the piecewise prefill graph. |
| `--attention-backend` | `_init_attention_backends` | Which attention implementation, which changes graph eligibility. |
| `--tp-size`, `--dp-size`, `--enable-dp-attention` | DP/TP alignment in `get_batch_sizes_to_capture` | Padding rules. |
| `--enable-two-batch-overlap` | `get_batch_sizes_to_capture` | Alignment width becomes per request. |
| `--speculative-algorithm` | `DecodeCudaGraphRunner` | Ragged verify layouts must be captured. |
| `--enable-debug-cuda-graph`, capture profile options | `capture_profile.py` | Dump graphs for inspection. |

## How it connects

- **← From §03:** `run_batch` builds the `ScheduleBatch` and calls `ModelRunner.forward`; under overlap the call only launches.
- **← From §04:** the KV pool, request table and page tables are read through `ForwardBatch`.
- **← From §06:** the attention backend is chosen here (`_get_attention_backend`) and its metadata is initialized at capture and replay.
- **← From §07:** the model object being run is loaded there; the graph captures its exact forward.
- **→ To §08:** logits leave the runner and the sampler turns them into tokens.
- **→ To §09:** speculative verify/draft modes are `ForwardMode`s and have their own graph buckets.
- **→ To §11:** DP attention padding, PP proxy tensors and EPLB hooks live in the forward path.

## Not confirmed

- The exact captured batch-size defaults depend on the model and hardware; I read the selection code, not a specific deployment's config.
- The prefill graph's shape-key rules are long and backend-specific; I summarized the mechanism, not every predicate.
- I did not trace `torch.compile` integration beyond seeing the `compile_bs` list and the flag.
- The breakable-graph backend's internals are only outlined here.
