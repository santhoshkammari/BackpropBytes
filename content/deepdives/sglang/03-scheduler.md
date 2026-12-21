# 03. The scheduler

> Scope: `python/sglang/srt/managers/scheduler.py` (8,516 lines), `schedule_batch.py` (2,204 lines), `managers/req.py`, `managers/schedule_policies/` (`policy.py`, `planner.py`, `bounded_lpm.py`, `rankers/`), `managers/scheduler_components/` (`prefill_admission.py`, `request_list.py`, `request_retirer.py`, `inflight_steps.py`, `dp_attn.py`, `invariant_checker.py`, and the rest). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["ingest_requests: ZMQ recv"] --> B["handle_generate_request: build or reuse Req"]
  B --> C["waiting_queue, ordered by SchedulePlanner"]
  C --> D["get_new_batch_prefill: PrefillAdder fits requests into a budget"]
  D --> E["new prefill ScheduleBatch"]
  F["running_batch: decode requests"] --> G["update_running_batch"]
  G --> H{"check_decode_mem OK?"}
  H -->|"yes"| I["prepare_for_decode"]
  H -->|"no"| J["retract_decode: evict victims, requeue or abort"]
  E --> K["get_next_batch_to_run picks prefill or decode"]
  I --> K
  J --> K
  K --> L["run_batch: ModelRunner forward"]
  L --> M["process_batch_result: append tokens, check finish"]
  M --> F
  M --> N["output streamer to DetokenizerManager"]
```

The scheduler is the GPU-facing process. It owns the waiting queue, the running batch, the KV pool, the radix tree, the model runner, and the per-step decision of what to run next. It runs in its own OS process, one per TP/PP rank (or one per DP rank behind a controller), and it never shares Python objects with the tokenizer or detokenizer processes.

## What this part does

- **In:** tokenized requests from the tokenizer manager (`TokenizedGenerateReqInput`), control messages (abort, pause, weight update, LoRA load, cache flush), and the results of the previous GPU forward.
- **Out:** `BatchTokenIDOutput` rows to the detokenizer, control replies back to the tokenizer manager, Prometheus metrics, and the GPU launches themselves.
- **Why it exists:** it is the only process that decides how the finite KV pool and the GPU are spent. Everything else exists to feed it or to drain it.

## File map

| Path | One line |
| - | - |
| `managers/scheduler.py` | `Scheduler`: init, event loops, `get_next_batch_to_run`, `run_batch`, `process_batch_result`, abort/pause/weight/LoRA handlers. |
| `managers/schedule_batch.py` | `ScheduleBatch`, `retract_decode`, `retract_victim`, `decode_retraction_order`, batch tensor prep and filtering. |
| `managers/req.py` | `Req`, `ReqKvInfo`, `ReqLogprob`: one request's state, KV accounting, finish state. |
| `managers/schedule_policies/policy.py` | `SchedulePolicy` enum: `lpm`, `dfs-weight`, `hrrn`, `shortest-prefill-first`, `uniboost`, `fcfs`, `lof`, `random`, `routing-key`. |
| `managers/schedule_policies/planner.py` | `SchedulePlanner`: ranks the waiting queue, computes prefix matches, handles bounded-LPM batches. |
| `managers/schedule_policies/bounded_lpm.py` | `BoundedLpmAdmission`: caps how much of the queue is ranked per pass. |
| `managers/schedule_policies/rankers/` | `lpm.py`, `dfs_weight.py`, `hrrn.py`, `shortest_prefill.py`, `uniboost.py`, `cache_agnostic.py`, `base.py`. |
| `managers/scheduler_components/prefill_admission.py` | `PrefillAdder`: fits requests into one prefill batch within token, KV, request and state-slot budgets; chunking decisions. |
| `managers/scheduler_components/request_list.py` | `ReqList` wait/running containers with reorder support. |
| `managers/scheduler_components/request_retirer.py` | `RequestRetirer`: retract a request with KV backup or abort it. |
| `managers/scheduler_components/inflight_steps.py` | The overlap pipeline of launched-but-unprocessed batches. |
| `managers/scheduler_components/dp_attn.py` | DP attention adapter: MLP sync preparation, decode-to-extend conversion. |
| `managers/scheduler_components/new_token_ratio_tracker.py` | Adaptive new-token ratio used by admission and retraction. |
| `managers/scheduler_pp_mixin.py` | Pipeline-parallel scheduling helpers. |
| `managers/prefill_delayer.py`, `min_free_slots_delayer.py` | Admission pacing knobs. |

## How it works, step by step

### 1. Process shape

`Scheduler.__init__` (line 621) is a long assembly. It builds or receives: `ServerArgs` and the runtime context namespaces; `PortArgs` IPC channels; the tokenizer (for input length checks); the TP worker and `ModelRunner`; the memory pools and the `RadixCache`; the grammar manager; the metrics collector; the output streamer; the request retirer; the DP attention adapter; and dozens of optional components (profiler, weight updater, LoRA drainer, KV event publisher, load publisher, decode offload manager, HiSparse coordinator, invariant checker, GC controller). Many features are mixins or component objects rather than fields on one giant class.

`run_scheduler_process` (line 8407) is the child entry point. It reconstructs the args from the pipe, calls `configure_scheduler_process`, then enters `dispatch_event_loop` (line 8303), which chooses `event_loop_normal` or `event_loop_overlap` from the overlap setting.

### 2. The two event loops

`event_loop_normal` (line 2563) is the simple shape: receive, schedule, run, process, repeat.

`event_loop_overlap` (line 2600) is the default when overlap is enabled. Its trick is that `run_batch` only *launches* the forward on a CUDA stream. The CPU then does the next step's scheduling work while the GPU is busy, and processes the previous batch's result in that window:

```python
while True:
    ingest_requests()
    process_last_batch_early = should_process_last_batch_early(last_batch)
    if process_last_batch_early:
        pop_and_process()                     # CPU work during the GPU gap
    plan = get_next_batch_to_run(running_batch, last_batch)
    running_batch, batch = plan.running_batch, plan.batch_to_run
    if batch:
        result = run_batch(batch)              # launch only
        apply_war_barrier()                   # fence read-after-write hazards
        inflight_steps.push(InflightStep(batch.copy(), result))
    if last_batch and not process_last_batch_early:
        pop_and_process()
    last_batch = batch
    invariant_checker.run(BUSY, batch)
```

The `InflightStep` queue makes the pipeline explicit. `_apply_war_barrier` and the two streams (`schedule_stream` and `forward_stream` in `init_streams`) keep the CPU-side tensor writes from racing the GPU reads from the previous step.

`should_process_last_batch_early` decides whether the previous result must be processed *before* scheduling, not after. It returns true for diffusion-LLM batches that need their result, for prefills when `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` is set (TTFT), and for batches whose grammar FSM or custom logit processor needs the sampled tokens before the next launch.

### 3. Intake: from IPC to `Req`

`ingest_requests` (line 2746) receives from the input socket and `process_input_requests` (line 2831) dispatches by type. A generation request goes to `handle_generate_request` (line 3953) → `_handle_generate_request` (line 3969), a very large function that:

- builds a `Req` (or reuses one for sessions and retracted requests) from the tokenized input;
- resolves multimodal inputs (`_get_multimodal_inputs`, `_process_and_broadcast_mm_inputs`) and M-RoPE positions;
- sets `max_new_tokens`, stop conditions, sampling params, priority, LoRA id, `cache_salt`, `extra_key`, and PD bootstrap fields;
- prefetches KV from storage tiers if HiCache has a hit (`_prefetch_kvcache`);
- calls `_add_request_to_queue` (line 4700), which puts the request in `waiting_queue`.

Aborts go through `abort_request` (line 7721). Pause and continue are `pause_generation` / `continue_generation` (lines 7745, 7879), and while paused the loop only records state.

### 4. Choosing what to run: `get_next_batch_to_run`

Line 5148. In order:

1. `process_pending_chunked_abort`, `_process_hicache_events`.
2. **Merge the last prefill batch into the running batch.** If `last_batch` was an extend batch, its requests (minus the still-chunked one, minus staged diffusion requests) are filtered and merged into `running_batch` with `merge_batch`. This is the point where prefilled requests become decode requests.
3. `running_batch.filter_batch()`: drop finished requests every step, because under overlap a prefill's requests can be merged before their result finishes them.
4. Elastic-EP admission gate: if a scale-down reconfiguration is in flight, run nothing.
5. **Try prefill:** `get_new_batch_prefill` unless a diffusion-LLM manager or prefill delayer handles this step.
6. **Else decode:** `update_running_batch` on the running batch.
7. DP attention preparation (`maybe_prepare_mlp_sync_batch`), decode→extend conversion when a heterogeneous DP step must be replayable, ngram-embedding preparation, then `set_schedule_time_batch`.

The result is a `NextBatchPlan(batch_to_run, running_batch)`.

### 5. Prefill admission: `PrefillAdder`

`_get_new_batch_prefill_raw` (line 5488) is the front half:

- wake grammars that finished compiling (`grammar_manager.get_ready_grammar_requests`);
- early-exit if the batch is full or the queue is empty and nothing is chunked;
- honor the `min_free_slots_delayer`, which can hold prefills back to leave request slots;
- check `get_num_allocatable_reqs`, and if zero, try to release a request slot from the tree cache or mark the batch full;
- **rank the waiting queue:** `waiting_queue.reorder(schedule_planner.calc_priority(...))`;
- compute the chunk size (`chunked_prefill_size`, possibly predicted by `dynamic_chunk_sizer`) and `max_prefill_tokens`;
- construct `PrefillAdder` with the page size, budgets, tree cache, running-batch rows and the state-slot limits.

`PrefillAdder` (in `prefill_admission.py`, line 228) then walks candidates from the planner and, per request, `add_one_req` (line 1306) → `_select_prefill_admission` (line 1537) → `_commit_prefill_admission` (line 1677) decides:

- **match prefix** in the tree cache: `_lock_node` locks the matched nodes;
- **charge** the budget: `_check_prefill_budget` (line 475) accounts new tokens, KV tokens including a decode projection for future steps, state slots (Mamba/SWA), request rows, and (on AMD) attention tiles;
- **chunk** if the request does not fit: `add_chunked_req` (line 991) / `_fit_next_chunk` (line 1048) decides how many tokens fit this step and stores the request as `self.chunked_req`;
- **stop** at the first refusal that the policy says should end the pass (`AddReqResult` in `prefill_admission.py` line 147).

The outcome is one extend `ScheduleBatch` plus the running batch. Requests admitted get their KV rows and their tree nodes locked; the rest stay in the waiting queue.

### 6. Ranking policy: `SchedulePlanner`

`calc_priority` (planner.py line 214) sorts the waiting queue with the configured ranker:

| Policy | Ranker | Order |
| - | - | - |
| `lpm` (default) | `LpmRanker` | Longest matched prefix first, FCFS fallback. |
| `dfs-weight` | DFS-weight over the radix tree | Depth-first tree order, so siblings share parents. |
| `hrrn` | Highest response ratio next | Token-based aging: old requests rise. |
| `shortest-prefill-first` | Shortest extend length first | Small prefills first. |
| `uniboost` | Tail-aware admission boosting | Boosts requests that fill a tail. |
| `fcfs` / `lof` / `random` / `routing-key` | Cache-agnostic | Arrival, longest output first, random, routing-key frequency. |

Before ranking, `_compute_prefix_matches` walks the tree for each candidate (capped by `BoundedLpmAdmission` so a huge queue is not fully ranked each step) and stores `num_matched_prefix_tokens` on the `Req`. The ranker only sorts; it never decides KV.

### 7. Decode: `update_running_batch`

Line 6159, with `_try_update_running_batch` (line 6168) and `_finish_running_batch` (line 6224):

1. Filter requests whose results are still in flight but already finished.
2. `check_decode_mem()`: does the KV pool have room for one more token per running request (plus speculative rows)?
3. If not, and some requests are finishing this step anyway, skip decode and run nothing.
4. If not (or forced for testing), `retract_decode`.
5. Else `prepare_for_decode`: build the one-token input ids, positions (`out_cache_loc`, seq lens), and sampling metadata; decay the new-token ratio.

### 8. Retraction: `retract_decode`

`schedule_batch.py` line 355.

```python
def retract_decode(batch, request_retirer):
    order = decode_retraction_order(batch.reqs)   # most-preferred first
    order = beam_retraction_order(order, batch.reqs)
    retracted, abort = [], []
    first = True
    while first or not batch.check_decode_mem(selected_indices=order):
        if len(order) == 1:
            break                                # always keep one
        first = False
        req = batch.reqs[order.pop()]            # least-preferred victim
        if retract_victim(req, request_retirer, evict_for_req_count=len(order)):
            retracted.append(req)
        else:
            abort.append(req)
    ...
    batch.filter_batch(keep_indices=order)
    return retracted, NewTokenRatioTracker.estimate_new_token_ratio_after_retract(batch.reqs), abort
```

`decode_retraction_order` (line 315) keeps best: by default it sorts by `(len(output_ids), -len(origin_input_ids))` descending, so the *least* preferred to keep is the one popped first, i.e. the request with the most output tokens is retracted first (it has the most KV to free). With `retraction_policy == "priority"` it sorts by priority first, then the same length key.

`retract_victim` (line 274) is where the request's fate is decided: beam groups are aborted (they cannot be retracted), otherwise `request_retirer.retract(req, offload_kv=True)` tries to back the KV up (host pool under PD decode) and requeue. If no backup exists it is aborted with `503` (or `500` under a PD host pool that is exhausted). Retracted requests go back through `_add_request_to_queue(is_retracted=True)` and re-enter prefill later, where the radix cache can give them their old prefix back.

### 9. Running and processing

`run_batch` (line 6429) prepares the forward inputs (ids, positions, KV indices, attention metadata, sampling info, speculative state), calls the model runner, and returns the GPU result handle. `process_batch_result` (line 6923) dispatches to prefill or decode processing: it appends sampled tokens to each `Req`, updates logprobs, checks stop conditions (`max_new_tokens`, stop ids, stop strings at the detokenizer, grammar finish), frees KV of finished requests, unlocks tree nodes, and streams rows through `output_streamer`.

### 10. What else lives in the process

The scheduler also owns: weight updates (`weight_updater.py`, `handle_update_weight_version`), LoRA load/unload (`load_lora_adapter`), KV cache flush (`flush_cache`, line 7458), HiCache attach/detach, session open/close, expert distribution updates, elastic EP scale (`handle_scale_elastic_ep`, line 7901), pause/continue with retraction (`_retract_batches`, line 7785), profiling, and the invariant checker that asserts internal consistency each step.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `Req` | `req.py` | `rid`, `origin_input_ids`, `output_ids`, `prefix_len`, `extend_input_len`, `kv` (`ReqKvInfo`), `sampling_params`, `priority`, `num_matched_prefix_tokens`, `to_finish`, `lora_id`, `cache_salt`, `extra_key`, `bootstrap_*` (PD), `time_stats`. |
| `ReqKvInfo` | `req.py` | KV row/segment bookkeeping per sub-pool: allocated, committed, evicted lengths, `mark_kv_released`, `max_evicted_seqlen`. |
| `ScheduleBatch` | `schedule_batch.py` | `reqs`, `req_to_token` rows, `input_ids`, `seq_lens`, `out_cache_loc`, `forward_mode`, `chunked_req`, `batch_is_full`, `is_prefill_only`, sampling info, tree-cache reference. |
| `PrefillAdder` | `prefill_admission.py` | `rem_total_tokens`, `rem_input_tokens`, `rem_chunk_tokens`, chunk size, state-slot budget, `chunked_req`, `page_size`, `tree_cache`. |
| `SchedulePlanner` | `planner.py` | Ranker instance, `BoundedLpmAdmission`, prefix-match bookkeeping, storage-prefetch queue. |
| `NewTokenRatioTracker` | `scheduler_components/new_token_ratio_tracker.py` | Adaptive estimate of tokens per request used to reserve KV for future decode. |
| `NextBatchPlan` | `scheduler.py` | `batch_to_run`, `running_batch`. |

## Pseudocode

One prefill decision, simplified:

```python
def get_new_batch_prefill(running_batch):
    if running_batch.batch_is_full or (waiting_queue.empty() and chunked_req is None):
        return None, running_batch
    if num_allocatable_reqs(running_batch) <= 0:
        running_batch.batch_is_full = True
        return None, running_batch

    waiting_queue.reorder(planner.calc_priority(waiting_queue, running_batch.reqs))
    adder = PrefillAdder(page_size, tree_cache, running_batch, token_budget, chunk_size, ...)

    # a request left over from a previous chunk goes first
    if chunked_req is not None:
        adder.add_chunked_req(chunked_req)

    for req in planner.admission_candidates(waiting_queue):
        result = adder.add_one_req(req, ...)
        if result == AddReqResult.NO_TOKEN:
            break
        if result == AddReqResult.OTHER:
            break

    return adder.build_batch(running_batch), running_batch
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--schedule-policy` (`lpm`, `dfs-weight`, `hrrn`, `shortest-prefill-first`, `uniboost`, `fcfs`, `lof`, `random`, `routing-key`) | `SchedulePlanner` | Order of the waiting queue. |
| `--schedule-conservativeness` | `NewTokenRatioTracker`, budget | How much KV is reserved for future decode tokens. |
| `--chunked-prefill-size` | `_get_new_batch_prefill_raw` | Max tokens per prefill step; `-1` disables chunking. |
| `--max-prefill-tokens` | `_get_new_batch_prefill_raw` | Hard cap for one prefill batch. |
| `--max-running-requests` | `get_max_running_requests` | Cap on concurrent requests. |
| `--max-total-tokens`, `--mem-fraction-static` | memory pools | Size of the KV pool the scheduler spends. |
| `--retraction-policy` (`length` default, `priority`) | `decode_retraction_order` | Which request is retracted first. |
| `--schedule-low-priority-values-first` | `decode_retraction_order` | Priority direction. |
| `--enable-mixed-chunk` | `num_mixed_decode_tokens` | Let decode rows ride in the prefill batch. |
| `--disable-overlap-schedule` | `dispatch_event_loop` | Use `event_loop_normal`. |
| `--enable-priority-preemption` | `_get_new_batch_prefill_raw` | Allow prefills to preempt decodes. |
| `--min-free-slots-delay` | `min_free_slots_delayer` | Hold prefills to keep request slots free. |
| `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` | `should_process_last_batch_early` | Process prefill results before the next launch (TTFT). |
| `--prefill-delayer-*` | `prefill_delayer.py` | Pace prefill admission against decode load. |

## How it connects

- **← From §02:** requests arrive as `TokenizedGenerateReqInput`; outputs leave as `BatchTokenIDOutput`.
- **→ To §04:** every admission calls the radix tree for a prefix match and locks nodes; retraction and finishing unlock them; the KV allocator sizes every budget.
- **→ To §05:** `run_batch` calls `ModelRunner.forward`; the overlap loop depends on its stream and graph replay.
- **→ To §08:** sampling metadata is prepared here and the sampler runs inside the forward.
- **→ To §09:** speculative decoding changes `check_decode_mem` (more rows per request) and the verification step in `process_batch_result`.
- **→ To §10:** in PD mode the scheduler is a prefill scheduler, a decode scheduler, or both, and retraction can back up KV.
- **→ To §11:** DP attention and elastic EP are adapters inside the scheduling decision.
- **→ To §14:** nearly every knob is a `ServerArgs` field read through `runtime_context`.

## Not confirmed

- The exact `AddReqResult` cases and the per-branch stop rules inside `_select_prefill_admission` are long; I read the main path, not every branch.
- I did not measure how often each schedule policy is chosen in practice; the table describes the rankers' sort keys, not their benchmark behaviour.
- The interaction between `dynamic_chunk_sizer` predictions and the actual chunk fit is summarized, not traced line by line.
- Retraction KV backup paths depend on the PD connector; §10 has the details.
