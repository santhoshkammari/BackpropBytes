# 09. Speculative decoding

> Scope: `python/sglang/srt/speculative/` (80+ modules, ~36,000 lines: `spec_info.py`, `spec_registry.py`, `base_spec_worker.py`, `eagle_worker_v2.py`, `eagle_info.py`, `ngram_worker.py`, `dflash_worker_v2.py`, `dfly_worker_v2.py`, `uno_worker_v2.py`, `dmtp_worker.py`, `ragged_verify.py`, `spec_utils.py`, `verify_*` helpers). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["Decode request in running batch"] --> B{"Spec algorithm"}
  B -->|"EAGLE, MTP, UNO"| C["Draft worker: small model proposes k tokens"]
  B -->|"ngram"| D["Ngram lookup over prompt and output"]
  B -->|"DFlash, DFLY, DSPARK"| E["Draft model family"]
  C --> F["EagleVerifyInput: draft tree"]
  D --> F
  E --> F
  F --> G["Target forward in TARGET_VERIFY mode"]
  G --> H["Verify logits per draft row"]
  H --> I["Tree or block accept: longest accepted prefix plus one bonus token"]
  I --> J["Commit accepted KV into the target cache"]
  I --> K["Rollback grammar and penalties for rejected rows"]
  J --> L["Append accepted tokens, continue decode"]
```

Speculative decoding trades extra compute for fewer target forwards. A cheap drafter guesses several tokens, and the target model checks all of them in one batched forward: the longest prefix that matches the target's own distribution is accepted, plus one token sampled at the first rejection. The output distribution is unchanged if the acceptance rule is correct; only the speed changes.

## What this part does

- **In:** a running decode batch, a draft model (or ngram tables, or a diffusion drafter), and the target model's KV cache.
- **Out:** for each request, an accepted token sequence longer than one, committed into the target KV cache, with grammar, penalty and output state advanced consistently.
- **Why it exists:** decode is memory-bound and launches one kernel per token. Verifying 4 draft tokens costs roughly one forward instead of four if the batch stays small, so latency per accepted token drops.

## File map

| Path | One line |
| - | - |
| `speculative/spec_info.py` | `SpeculativeAlgorithm` enum with capability predicates, `SpecInput` / `SpecInputType`, registration hooks. |
| `speculative/spec_registry.py` | Plugin registry: `register_algorithm`, `CustomSpecAlgo`, worker factories, server-arg validators. |
| `speculative/base_spec_worker.py` | `BaseSpecWorker` and `EagleDraftWorkerBase`: draft runners, memory pools, HiCache draft plan, attention backends, CUDA graph init. |
| `speculative/eagle_worker_v2.py` | `EagleDraftWorker` (draft forward, top-k tree, draft extend) and `EAGLEWorkerV2` (prefill/decode generation, verify). 2,400+ lines. |
| `speculative/eagle_info.py` | `EagleDraftInput`, `EagleDraftExtendInput`, `EagleVerifyInput`: the tensors each phase needs. |
| `speculative/ngram_worker.py`, `ngram_info.py`, `cpp_ngram/` | Ngram-based drafting with no draft model. |
| `speculative/dflash_worker_v2.py`, `dflash_*.py` | DFlash family: fused select, sparse verify, draft ring, DP, disaggregation. |
| `speculative/dfly_worker_v2.py`, `uno_worker_v2.py`, `dmtp_worker.py`, `frozen_kv_mtp_worker_v2.py`, `standalone_worker_v2.py`, `inkling2_mtp_worker.py` | Other draft families. |
| `speculative/ragged_verify.py` | `RaggedVerifyLayout`: per-request verify lengths, indptr, graph bucketing. |
| `speculative/spec_utils.py` | Draft sampling, top-k selection, simulated acceptance, KV moves, mamba commit, PP/TP contexts. |
| `speculative/spec_sampling_mask.py`, `spec_tp_sync.py` | Sampling masks and TP synchronization for speculative steps. |
| `speculative/online_acceptance_estimator.py`, `adaptive_spec_params.py`, `adaptive_runtime_state.py` | Measure acceptance online and adapt draft length or parameters. |
| `speculative/eagle_draft_cuda_graph_runner.py`, `eagle_draft_extend_cuda_graph_runner.py`, `multi_layer_eagle_draft_extend_cuda_graph_runner.py`, `uno_cuda_graph_runner.py`, `frozen_kv_mtp_cuda_graph_runner.py` | Draft-side CUDA graphs. |
| `speculative/*_disaggregation.py` | Draft KV handling across PD split. |

## How it works, step by step

### 1. The algorithm enum and its capabilities

`SpeculativeAlgorithm` (`spec_info.py`, line 46) is an `Enum` of built-ins: `DFLASH`, `UNO`, `DSPARK`, `DFLY`, `EAGLE`, `EAGLE3`, `FROZEN_KV_MTP`, `STANDALONE`, `NGRAM`, `MTP`-style variants. Plugin algorithms are `CustomSpecAlgo` objects registered through `spec_registry`.

The enum is not just a name. It answers capability questions that the scheduler and runner branch on:

- `is_eagle()`, `is_eagle3()`, `is_frozen_kv_mtp()`, `is_dflash()`, `is_uno()`, `is_dspark()`, `is_dfly()`, `is_ngram()`, `is_standalone()`;
- `uses_block_verify()`: the verify layout is a block rather than a tree;
- `supports_ragged_verify()`, `supports_decode_radix_cache()`, `supports_mixed_chunk()`, `supports_sampling_barrier()`, `supports_target_verify_for_draft()`;
- `has_draft_kv()`, `has_draft_model()`, `carries_draft_hidden_states()`;
- `get_num_tokens_per_req_for_target_verify()`, `resolve_max_speculative_num_draft_tokens()`;
- `create_worker(...)`, which builds the worker class for this algorithm and platform.

This is how one code path can serve a draft model that shares the target's KV, a draft that has its own KV pool, and a draft that is just an ngram table, without `isinstance` chains everywhere.

### 2. Spec inputs

`SpecInput` (`spec_info.py`, line 490) is the abstract payload exchanged between the phases, tagged with `SpecInputType` (line 470). Concrete ones:

- `EagleDraftInput` (`eagle_info.py`, line 171): hidden states, top-k token ids and probabilities, positions, KV indices for the draft forward. `merge_batch` merges several requests' draft inputs; `filter_batch` drops finished ones.
- `EagleDraftExtendInput` (line 332): the prefill-side draft input.
- `EagleVerifyInput` (line 18): the draft tree for verify: draft token ids, tree parents, per-row lengths, positions. `max_tree_depth()`, `tree_topk()` and `generate_attn_arg_prefill()` describe it to the attention backend.
- Ngram, DFlash and UNO have their own info structs (`ngram_info.py`, `dflash_info.py`, `dflash_info_v2.py`, `uno_info.py`).

### 3. The draft step

`EagleDraftWorker.draft` (`eagle_worker_v2.py`, line 793) runs the draft model for one or more steps over the batch:

1. Gather the last token's hidden state from the target (EAGLE-style drafters take the target's hidden state and embedding as input, not just the token).
2. Run the draft forward (`draft_forward`, line 889), which may itself use CUDA graphs (`eagle_draft_cuda_graph_runner.py`).
3. Sample `topk` candidates per step, build a tree of draft tokens (`select_top_k_tokens` in `spec_utils.py`).
4. Return an `EagleDraftInput` with the tree and the draft KV indices.

DFlash and DFLY draft differently (`dflash_fused_select.py`, `dflash_sparse_verify.py`), and ngram drafting (`ngram_worker.py`) just looks up a suffix in a table built from the prompt and generated text, with no model at all.

### 4. The verify step

`EAGLEWorkerV2.verify` (`eagle_worker_v2.py`, line 2364) calls `run_eagle_verify` with the batch, the target worker, the KV pools, the plan stream, `topk`, `num_draft_tokens`, and the post-verify graphs.

The target forward runs in `ForwardMode.TARGET_VERIFY`, an extend mode where the "prompt" is the draft tree. Each draft row attends only to its ancestors. The result is one logits row per draft row plus the anchor row.

Then acceptance:

1. Compare each draft token's probability under the target with its probability under the draft (the standard speculative sampling rule), or use greedy matching when temperature is 0.
2. Walk the tree from the root, accept while the token matches, and at the first mismatch sample a replacement token from the residual distribution.
3. The accepted path is a prefix plus one bonus token.

`VerifyRows` / `VerifyAccept` / `TreeAccept` / `BlockAccept` (§08) hold the row layout and the accept masks. `move_accept_tokens_to_target_kvcache` (`spec_utils.py`, line 889) copies the accepted rows' KV into the target cache contiguously, and the mamba helpers (`prepare_mamba_track_for_verify`, `commit_mamba_states_after_verify`) do the same for recurrent state.

### 5. Ragged verify and graph buckets

Draft trees are ragged: request A proposes 5 tokens, request B proposes 2. `RaggedVerifyLayout` (`ragged_verify.py`, line 46) packs them:

- `verify_lens` per request, `extend_start_loc`, `qo_indptr_device`;
- `graph_num_tokens`: the padded total used to pick a captured CUDA graph bucket (`round_up_grid`);
- optional `cap` for capped padded variants, and host copies for planning.

`RaggedVerifyMode` (`static`, `cap-accept`, `compact`) controls how tightly the layout packs. `build_ragged_target_verify_geometry` and `compute_target_verify_graph_key` (line 269) turn a live batch into a graph key, so the decode graph runner (§05) can replay it.

### 6. Draft KV and shared state

A draft model may have its own KV pool or share the target's. `BaseSpecWorker` handles the memory side: `primary_draft_kv_pool`, `alloc_memory_pool`, `init_attention_backends`, `init_cuda_graphs`, and a `HiCacheDraftPlan` for how draft KV maps to host cache. `EagleDraftWorker.alloc_memory_pool` (line 283) sizes the draft pool, `_share_target_embed_and_head` (line 278) shares embedding and LM head with the target when possible, and `_maybe_quantize_draft_lm_head` (line 462) can quantize the draft head.

`draft_parallel.py` and `DraftParallelLayout` describe how the draft is sharded (it need not match the target's TP layout), and `draft_pp_context` / `draft_tp_context` in `spec_utils.py` switch context around draft code.

### 7. Prefill and decode integration

`EAGLEWorkerV2.forward_batch_generation` (line 1795) is the front door used by the scheduler's TP worker:

- for a prefill batch: run the target prefill, then `draft_extend` (line 1153) to prime the draft model with the prompt's hidden states, possibly split (`_draft_extend_for_prefill_split`);
- for a decode batch: draft, verify, accept, commit.

`dp_spec_prefill_coordination.py` coordinates prefill and decode across DP ranks so spec drafts do not deadlock with DP attention (§11).

### 8. Adaptive draft length

`online_acceptance_estimator.py` measures how many draft tokens are actually accepted, and `adaptive_spec_params.py` / `adaptive_runtime_state.py` adjust the number of draft tokens or other parameters at runtime. Drafting too many tokens wastes verify compute; too few leaves speed on the table.

### 9. PD disaggregation

Under prefill/decode disaggregation (§10), the draft KV must follow the request. `eagle_disaggregation.py`, `ngram_disaggregation.py`, `dflash_disaggregation.py` and `build_disagg_draft_input` (`spec_info.py`) decide what draft state moves with the KV transfer, and `decoupled_spec_io.py` handles the IPC.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `SpeculativeAlgorithm` | `spec_info.py` | Enum value; capability predicates; `create_worker`. |
| `SpecInput` / `SpecInputType` | `spec_info.py` | Type tag; `pad_batch`, `is_draft_input`, `is_verify_input`. |
| `EagleDraftInput` | `eagle_info.py` | Hidden states, top-k ids/probs, positions, draft KV indices, seq lens. |
| `EagleVerifyInput` | `eagle_info.py` | Draft token ids, tree parents, row lengths, positions, top-k. |
| `RaggedVerifyLayout` | `ragged_verify.py` | `verify_lens`, `graph_num_tokens`, `extend_start_loc`, `qo_indptr_device`, `cap`, host mirrors. |
| `HiCacheDraftPlan` | `base_spec_worker.py` | Draft KV ↔ host cache mapping. |
| `DraftParallelLayout` | `configs/draft_parallel.py` | Draft TP/DP layout. |
| `SpecRuntimeState` | `adaptive_runtime_state.py` | Adaptive draft parameters. |

## Pseudocode

The decode loop with spec, simplified:

```python
def forward_batch_generation(batch):
    if batch.is_prefill():
        out = target_worker.forward(batch)          # normal extend
        draft_worker.draft_extend(batch, out.hidden)  # prime the draft
        return out

    draft_input = draft_worker.draft(batch)          # tree of k tokens per request
    verify_input = EagleVerifyInput.from_draft(draft_input, batch)
    verify_out = target_worker.forward(batch.with(verify_input))  # TARGET_VERIFY

    accepted = tree_accept(verify_out.logits, draft_input.tree,
                           draft_probs=draft_input.probs,
                           target_probs=verify_out.probs)
    move_accept_tokens_to_target_kvcache(batch, accepted)
    commit_mamba_states_after_verify(batch, accepted)
    batch.append_tokens(accepted.tokens)             # prefix + bonus
    return verify_out
```

Ragged graph bucketing, simplified:

```python
def compute_target_verify_graph_key(batch):
    lens = [1 + r.num_draft_tokens for r in batch.reqs]   # anchor + drafts
    layout = RaggedVerifyLayout.from_verify_lens(lens)
    bucket = round_up_grid(sum(lens), captured_token_grid)
    return (bucket, max(lens), layout.cap)
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--speculative-algorithm` (`EAGLE`, `EAGLE3`, `NGRAM`, `DFLASH`, `UNO`, `MTP`, ...) | `SpeculativeAlgorithm.from_string` | Which drafter. |
| `--speculative-draft-model-path` | worker init | The draft checkpoint. |
| `--speculative-num-steps`, `--speculative-eagle-topk`, `--speculative-num-draft-tokens` | draft/tree builders | Draft tree size and shape. |
| `--speculative-accept-threshold-single`, `--speculative-accept-threshold-acc` | acceptance | Sampling acceptance tuning. |
| `--speculative-attention-mode` | draft attention | Draft KV sharing. |
| `--speculative-moe-runner-backend`, draft MoE backend | `eagle_family_draft_moe_backends` | Draft expert backend. |
| `--enable-multi-layer-eagle` | `eagle_family_draft_moe_backends` | Multi-layer draft. |
| `SGLANG_RAGGED_VERIFY_MODE` | `read_ragged_verify_mode` | `static`, `cap-accept` or `compact`. |
| Adaptive spec flags | `adaptive_spec_params.py` | Runtime draft-length adaptation. |

## How it connects

- **← From §03:** the scheduler decides when to run a spec step, checks decode memory for the extra rows, and processes the accepted tokens.
- **← From §05:** draft and verify are `ForwardMode`s with their own CUDA graph buckets.
- **← From §06:** verify masks and ragged layouts are attention-backend capabilities.
- **← From §07:** the draft model is loaded like the target, and can share embedding and LM head.
- **← From §08:** acceptance and grammar rollback use the verify rows and `rollback(k)`.
- **→ To §10:** draft KV can be disaggregated alongside target KV.
- **→ To §11:** draft parallelism and DP coordination.
- **→ To §14:** acceptance rate and accepted length are key metrics.

## Not confirmed

- Each algorithm family (DFlash, DFLY, UNO, DSPARK, MTP) has its own draft mechanics; I describe the shared EAGLE-style path in depth and the others by role.
- Exact acceptance math depends on temperature and the sampling mode; I summarized the standard rule, not every branch.
- Adaptive parameter tuning policy is summarized from the module names and interfaces, not traced numerically.
- Draft CUDA graph capture details are only outlined.
