# 03. The scheduler — who runs in each step

> Scope: `vllm/v1/core/sched/` (all files), `vllm/v1/request.py`, `vllm/v1/core/encoder_cache_manager.py`, `vllm/config/scheduler.py`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: EngineCore.add_request(); Scheduler.add_request(); waiting queues: waiting, kv_holding_waiting, async_kv_waiting; EngineCore.step(); Scheduler.schedule(); 1. loop over ...
    AR["EngineCore.add_request()"] --> ADD["Scheduler.add_request()"]
    ADD --> WQ["waiting queues: waiting, kv_holding_waiting, async_kv_waiting"]
    LOOP["EngineCore.step()"] --> SCH["Scheduler.schedule()"]
    SCH --> RUN["1. loop over self.running"]
    SCH --> ADMIT["2. admit from waiting queues"]
    RUN --> KVM["KVCacheManager.allocate_slots()"]
    ADMIT --> KVM
    KVM -->|"None"| PRE["_preempt_request(): free blocks, back to waiting"]
    PRE --> WQ
    ADMIT --> ENC["EncoderCacheManager: encoder budget and cache"]
    ADMIT --> CONN["KV connector: get_num_new_matched_tokens()"]
    SCH --> OUT["SchedulerOutput"]
    OUT --> EXE["model_executor.execute_model()"]
    EXE --> MRO["ModelRunnerOutput"]
    MRO --> UPD["Scheduler.update_from_output()"]
    UPD --> CHK["append tokens, check_stop(), free blocks"]
    CHK --> ECO["EngineCoreOutputs to frontend"]
    WQ --> ADMIT
```

The scheduler runs once per engine step. It picks which requests run and how many tokens each one gets.
It has one token budget per step. Running requests use the budget first. Waiting requests then fill the rest.
It asks the KV cache manager for memory blocks. If memory is short, it preempts a running request.
After the GPU step, `update_from_output()` adds the new tokens, checks stop rules and frees finished requests.

## What this part does

The scheduler is the "traffic controller" of the vLLM engine core (the process that owns the GPU workers).
Each call to `Scheduler.schedule()` makes the plan for exactly one forward pass of the model.

**Inputs:**
- New requests from the engine core (`add_request()`), already tokenized. Each one becomes a `Request` object (`vllm/v1/request.py`).
- Free KV-cache memory, through `KVCacheManager` (section on the KV cache manager).
- Results of the previous step (`ModelRunnerOutput`): sampled tokens, accepted draft tokens, KV transfer results.

**Outputs:**
- A `SchedulerOutput` (`vllm/v1/core/sched/output.py`). It tells the workers: which requests run, how many tokens each, which KV blocks they own, which images to encode, which draft tokens to verify.
- `EngineCoreOutputs` per client (frontend), with new token ids and finish reasons.

**Core idea (from the code comment at the top of `Scheduler.schedule()`):**
There is no "prefill phase" and no "decode phase". Each request has two numbers:
- `num_computed_tokens`: how many tokens already have KV in the cache.
- `num_tokens_with_spec`: prompt tokens + output tokens + draft (speculative) tokens.

Each step, the scheduler gives tokens to requests so that `num_computed_tokens` "catches up" with `num_tokens_with_spec`.
A new prompt of 5000 tokens needs 5000 tokens of work. A decode needs 1 token (or 1 + k with speculative decoding).
A long prompt can get only part of its tokens in one step. That is chunked prefill.
The same rule covers prefix caching (start with a higher `num_computed_tokens`) and speculative decoding (more tokens to catch up).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Four requests as bars. The computed part is in the KV cache. Each step schedules the gap up to num_tokens_with_spec: a chunk of a 5000-token prompt, the rest after a prefix hit, 1 token for a decode, 1 plus k for spec decode."><title>Four requests as bars. The computed part is in the KV cache. Each step schedules the gap up to num_tokens_with_spec: a chunk of a 5000-token prompt, the rest after a prefix hit, 1 token for a decode, 1 plus k for spec decode.</title><desc>There is no prefill or decode phase: each step gives every request some of the gap between num_computed_tokens and num_tokens_with_spec.</desc>
<text class="h" x="20" y="24">Each step: computed catches up</text>
<text class="s m" x="130" y="48">0</text>
<text class="s m mono" x="460" y="48" text-anchor="end">num_tokens_with_spec</text>
<text class="s" x="20" y="77">new prompt</text>
<rect class="bxa" x="130" y="60" width="120" height="24"/><text class="s" x="190" y="77" text-anchor="middle">chunk</text>
<rect class="bx dash" x="250" y="60" width="210" height="24"/><text class="s m" x="355" y="77" text-anchor="middle">later steps</text>
<text class="s m" x="130" y="100">5000 prompt tokens → chunked prefill</text>
<text class="s" x="20" y="127">prefix hit</text>
<rect class="bxo" x="130" y="110" width="180" height="24"/><text class="s" x="220" y="127" text-anchor="middle">cached prefix</text>
<rect class="bxa" x="310" y="110" width="150" height="24"/><text class="s" x="385" y="127" text-anchor="middle">new tokens</text>
<text class="s m" x="130" y="150">prefix cache: start with higher computed</text>
<text class="s" x="20" y="177">decode</text>
<rect class="bxo" x="130" y="160" width="316" height="24"/><text class="s" x="288" y="177" text-anchor="middle">prompt + output</text>
<rect class="bxa" x="446" y="160" width="14" height="24"/>
<text class="s m" x="130" y="200">decode: need 1 token</text>
<text class="s" x="20" y="227">spec decode</text>
<rect class="bxo" x="130" y="210" width="274" height="24"/><text class="s" x="267" y="227" text-anchor="middle">prompt + output</text>
<rect class="bxa" x="404" y="210" width="14" height="24"/>
<rect class="bxa dash" x="418" y="210" width="42" height="24"/><text class="s" x="439" y="227" text-anchor="middle">k</text>
<text class="s m" x="130" y="250">spec decode: need 1 + k drafts</text>
<rect class="bxo" x="20" y="264" width="14" height="14"/><text class="s" x="40" y="276">computed (KV ready)</text>
<rect class="bxa" x="190" y="264" width="14" height="14"/><text class="s" x="210" y="276">this step</text>
<rect class="bx dash" x="290" y="264" width="14" height="14"/><text class="s" x="310" y="276">later</text>
</svg>
<figcaption>There is no prefill or decode phase: each step gives every request some of the gap between num_computed_tokens and num_tokens_with_spec.</figcaption>
</figure>

## File map

| Path | What it does |
|---|---|
| `vllm/v1/core/sched/scheduler.py` | `Scheduler`: the main class. `schedule()`, `update_from_output()`, preemption, encoder scheduling, KV connector hooks (4403 lines). |
| `vllm/v1/core/sched/async_scheduler.py` | `AsyncScheduler(Scheduler)`: adds output placeholders so the next step can be planned before the current step finishes. |
| `vllm/v1/core/sched/interface.py` | `SchedulerInterface` (abstract API the engine core calls) and `PauseState` enum. |
| `vllm/v1/core/sched/output.py` | `SchedulerOutput`, `NewRequestData`, `CachedRequestData`, `GrammarOutput`, `IterationDetails`, `KVConnectorBlockState`. |
| `vllm/v1/core/sched/request_queue.py` | `SchedulingPolicy` (FCFS, PRIORITY), `FCFSRequestQueue` (deque), `PriorityRequestQueue` (heap), `TalliedRequestQueue`, `create_request_queue()`. |
| `vllm/v1/core/sched/utils.py` | `check_stop()` (EOS, stop ids, length, repetition), `remove_all()`, `check_sequence_repetition()`. |
| `vllm/v1/core/sched/prefill_utils.py` | `WaitingPrefillEstimator`: estimates prefill tokens left for waiting requests, with memoized prefix-cache lookups. |
| `vllm/v1/core/sched/pp_utils.py` | `PPMicrobatchCap`: with pipeline parallelism, caps the per-step budget so prefill chunks fill every stage. |
| `vllm/v1/core/sched/dp_prefill_hold.py` | `PrefillHold`, `PrefillHoldPolicy`: cost model that holds prefills on all data-parallel ranks and releases them together (MoE with DP attention). |
| `vllm/v1/core/sched/prefix_lm_scheduler.py` | `PrefixLMScheduler`, `PrefixLMAsyncScheduler`: prefix-cache rules for PrefixLM requests (salt blocks by prefix digest, cap hits at the prefix). |
| `vllm/v1/core/sched/diffusion_scheduler.py` | `DiffusionScheduler`, `DiffusionAsyncScheduler`: canvas width and prompt-score holding for diffusion language models. |
| `vllm/v1/request.py` | `Request` (per-request state), `RequestStatus` enum, `StreamingUpdate`. |
| `vllm/v1/core/encoder_cache_manager.py` | `EncoderCacheManager`, `EncoderDecoderCacheManager`, `compute_mm_encoder_budget()`: bookkeeping for multimodal encoder outputs. |
| `vllm/config/scheduler.py` | `SchedulerConfig`: every scheduler knob, defaults, validation, `get_scheduler_cls()`. |

## How it works, step by step

### 1. Where the scheduler sits in the engine loop

The engine core makes the scheduler in `vllm/v1/engine/core.py`. It calls `vllm_config.scheduler_config.get_scheduler_cls()`.
`SchedulerConfig.get_scheduler_cls()` returns:
- `AsyncScheduler` if `async_scheduling` is true and no custom class is set.
- `Scheduler` otherwise.
- A custom class if `scheduler_cls` is set. `vllm/config/vllm.py` sets `DiffusionScheduler` / `DiffusionAsyncScheduler` for diffusion models. `vllm/model_executor/models/config.py` sets `PrefixLMScheduler` for PrefixLM models.

The simple loop is `EngineCore.step()`:

1. `scheduler.schedule(throttle_prefills)` makes a `SchedulerOutput`.
2. `model_executor.execute_model(scheduler_output, non_block=True)` starts the forward pass.
3. `scheduler.get_grammar_bitmask(scheduler_output)` builds the structured-output mask while the GPU runs.
4. `model_executor.sample_tokens(grammar_output)` samples.
5. `scheduler.update_from_output(scheduler_output, model_output)` updates state and makes outputs.
6. `post_step()` calls `scheduler.update_draft_token_ids()` (sync mode only) to store new draft tokens.

With async scheduling or pipeline parallelism, the engine uses `EngineCore.step_with_batch_queue()`. It keeps a queue of in-flight steps. It schedules the next step before the previous step's output is processed. Section 6 explains how the scheduler stays correct in that mode.

```mermaid
sequenceDiagram
    accTitle: 1. Where the scheduler sits in the engine loop
    accDescr: Sequence: "schedule(throttle_prefills)"; "allocate_slots() per request"; "new blocks or None"; "SchedulerOutput"; "execute_model(scheduler_output)"; ...
    participant EC as "EngineCore"
    participant S as "Scheduler"
    participant KV as "KVCacheManager"
    participant W as "Workers"
    EC->>S: "schedule(throttle_prefills)"
    S->>KV: "allocate_slots() per request"
    KV-->>S: "new blocks or None"
    S-->>EC: "SchedulerOutput"
    EC->>W: "execute_model(scheduler_output)"
    EC->>S: "get_grammar_bitmask()"
    EC->>W: "sample_tokens(grammar_output)"
    W-->>EC: "ModelRunnerOutput"
    EC->>S: "update_from_output()"
    S->>S: "append tokens, check_stop(), free blocks"
    S-->>EC: "EngineCoreOutputs per client"
```

### 2. The Request object and its states

`Request` (`vllm/v1/request.py`) holds all scheduler-side state of one request. The most important counters:

- `num_prompt_tokens`: prompt length.
- `num_tokens` (property): `len(_all_token_ids)`, which is prompt + output tokens.
- `num_tokens_with_spec` (property): `num_tokens + len(spec_token_ids)`.
- `num_computed_tokens`: tokens whose KV is computed (or loaded). The scheduler moves it forward right after scheduling, not after the GPU step.
- `num_output_placeholders`: async scheduling only. Output tokens that are scheduled but not yet returned.
- `num_in_flight_tokens`: tokens of steps whose output is not processed yet.
- `spec_token_ids`: draft tokens from the drafter, waiting to be verified.
- `is_prefill_chunk`: true if the last scheduled chunk did not reach the end of the known tokens.

`RequestStatus` is an `IntEnum`. Every value after `PREEMPTED` counts as finished (`RequestStatus.is_finished()` checks `status > PREEMPTED`).

```mermaid
flowchart LR
    accTitle: 2. The Request object and its states
    accDescr: Flowchart: new Request; WAITING; WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR; RUNNING; WAITING_FOR_REMOTE_KVS; PREEMPTED; ...
    NEW["new Request"] --> W["WAITING"]
    NEW --> G["WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR"]
    G -->|"grammar compiled"| W
    W -->|"admitted, blocks allocated"| R["RUNNING"]
    W -->|"async KV load starts"| RK["WAITING_FOR_REMOTE_KVS"]
    RK -->|"load finished"| W
    R -->|"no free blocks"| P["PREEMPTED"]
    P -->|"re-admitted, recompute"| R
    R -->|"turn done, resumable"| S["WAITING_FOR_STREAMING_REQ"]
    S -->|"next input chunk"| W
    R -->|"EOS, stop id, length"| F["FINISHED_STOPPED or LENGTH_CAPPED"]
    R -->|"abort, error, repetition"| FX["FINISHED_ABORTED, ERROR, REPETITION"]
```

A request with structured output (JSON schema, grammar) starts in `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`. The engine core starts grammar compilation with `StructuredOutputManager.grammar_init()`.

`Request.__lt__()` compares `(priority, arrival_time, request_id)`. The priority queue uses this order. A lower `priority` value runs first.

### 3. Queues: running and waiting

`Scheduler.__init__()` builds these containers:

- `self.running: list[Request]` — requests that own KV blocks and take part in steps. Order matters: the last item is the first victim for FCFS preemption.
- `self.waiting` — normal waiting requests.
- `self.kv_holding_waiting` — waiting requests that already hold KV blocks (for example, a finished async KV load). They are always drained first. The comment says a block holder must never sit behind a request whose failed allocation stops the scan.
- `self.async_kv_waiting` — requests that the KV connector may load asynchronously. Used only when `max_num_inflight_kv_loads` or `max_async_kv_loads_per_step` is set. This keeps throttled loads from blocking local requests.
- `self.deferred_waiting: set[Request]` — requests that the scan skipped, or that sit in a blocked status.
- `self.requests: dict[str, Request]` — every live request by id.

All three waiting queues come from `create_request_queue(policy, tally)` in `request_queue.py`:
- `FCFSRequestQueue` is a `deque`. `add_request()` appends, `pop_request()` pops left, `prepend_request()` adds to the front.
- `PriorityRequestQueue` is a `heapq` heap. "Prepend" just pushes, because order comes only from `Request.__lt__()`.
- `TalliedRequestQueue` wraps either one and reports entries and exits to a `QueuedWorkloadTally` for iteration-level logging.

`Scheduler._enqueue_waiting_request()` picks the queue: blocked status → also add to `deferred_waiting`; holds KV blocks → `kv_holding_waiting`; connector may load async and a load limit is set → `async_kv_waiting`; else → `waiting`.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Decision chain in _enqueue_waiting_request: a blocked request is also added to deferred_waiting; a request that holds KV blocks goes to kv_holding_waiting; a request the connector may load async with a load limit goes to async_kv_waiting; all others go to waiting."><title>Decision chain in _enqueue_waiting_request: a blocked request is also added to deferred_waiting; a request that holds KV blocks goes to kv_holding_waiting; a request the connector may load async with a load limit goes to async_kv_waiting; all others go to waiting.</title><desc>Three checks pick one of three waiting queues; a blocked request is also put in the deferred_waiting set.</desc>
<defs><marker id="vl03a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl03b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Where a waiting request goes</text>
<rect class="bxa" x="20" y="40" width="240" height="34" rx="5"/><text class="s mono" x="140" y="62" text-anchor="middle">_enqueue_waiting_request()</text>
<path class="ln" d="M140,74 V96" marker-end="url(#vl03a)"/>
<rect class="bx" x="20" y="98" width="240" height="34" rx="5"/><text class="s" x="140" y="120" text-anchor="middle">blocked status?</text>
<path class="ln dash" d="M260,115 H308" marker-end="url(#vl03a)"/><text class="s m" x="284" y="108" text-anchor="middle">also</text>
<rect class="bx dash" x="310" y="98" width="150" height="34" rx="5"/><text class="s mono" x="385" y="120" text-anchor="middle">deferred_waiting</text>
<path class="ln" d="M140,132 V154" marker-end="url(#vl03a)"/>
<rect class="bx" x="20" y="156" width="240" height="34" rx="5"/><text class="s" x="140" y="178" text-anchor="middle">holds KV blocks?</text>
<path class="lo" d="M260,173 H308" marker-end="url(#vl03b)"/><text class="s ok" x="284" y="166" text-anchor="middle">yes</text>
<rect class="bxo" x="310" y="156" width="150" height="34" rx="5"/><text class="s mono" x="385" y="178" text-anchor="middle">kv_holding_waiting</text>
<path class="ln" d="M140,190 V212" marker-end="url(#vl03a)"/><text class="s m" x="148" y="205">no</text>
<rect class="bx" x="20" y="214" width="240" height="48" rx="5"/><text class="s" x="140" y="234" text-anchor="middle">connector may load async</text><text class="s" x="140" y="252" text-anchor="middle">and a load limit is set?</text>
<path class="lo" d="M260,238 H308" marker-end="url(#vl03b)"/><text class="s ok" x="284" y="231" text-anchor="middle">yes</text>
<rect class="bxo" x="310" y="221" width="150" height="34" rx="5"/><text class="s mono" x="385" y="243" text-anchor="middle">async_kv_waiting</text>
<path class="lo" d="M140,262 V284" marker-end="url(#vl03b)"/><text class="s m" x="148" y="277">no</text>
<rect class="bxo" x="20" y="286" width="240" height="34" rx="5"/><text class="s mono" x="140" y="308" text-anchor="middle">waiting</text>
<text class="s m" x="20" y="346">Each queue: deque (FCFS) or heap (PRIORITY).</text>
<text class="s m" x="20" y="366">The scan takes kv_holding_waiting first.</text>
</svg>
<figcaption>Three checks pick one of three waiting queues; a blocked request is also put in the deferred_waiting set.</figcaption>
</figure>

`Scheduler.add_request()` handles two cases. A new id becomes a new entry in `self.requests`. It calls `connector.on_new_request()` and `_enqueue_waiting_request()`. A known id is a streaming-input update. It goes to `existing.streaming_queue` or starts the next turn through `_update_request_as_session()`.

### 4. The two budgets: tokens and inputs

At the start of `schedule()`:

```python
token_budget = self.max_num_scheduled_tokens          # --max-num-scheduled-tokens, default max_num_batched_tokens
input_budget = self.scheduler_config.max_num_batched_tokens
draft_slots  = spec.max_num_new_slots_for_drafting    # 0 without spec decode
```

- `token_budget` counts tokens the scheduler gives out.
- `input_budget` counts rows of the model input. Each scheduled request also uses `draft_slots` extra rows. Some drafters (the autoregressive draft-model input) add one extra row per request.
- When `input_budget <= draft_slots`, no more requests fit.
- With `PauseState.PAUSED_ALL`, `token_budget` is set to 0.
- With pipeline parallelism, `PPMicrobatchCap.apply()` can lower `token_budget` (see section 11).

The request-count limits:
- `max_num_running_reqs = max_num_seqs`. This sizes the model runner (buffers, CUDA graphs). The code asserts `len(self.running) <= self.max_num_running_reqs`.
- `max_num_active_reqs = max_num_active_seqs or max_num_seqs`. This is the admission limit into RUNNING. A request in `WAITING_FOR_STREAMING_REQ` still counts, because it holds a model-runner slot.

The end of `schedule()` asserts that `sum(num_scheduled_tokens) <= max_num_scheduled_tokens` and both budgets are not negative.

### 5. `schedule()` part 1 — the running requests

The scheduler first walks `self.running` in order. For each request it computes how many new tokens it needs:

```python
num_new_tokens = (request.num_tokens_with_spec
                  + request.num_output_placeholders
                  - request.num_computed_tokens)
```

Then it clips the number, in this order:
1. `long_prefill_token_threshold` (if > 0). The effective value comes from `_effective_long_prefill_threshold()`. It is 0 when chunked prefill is off or only one request exists. In adaptive mode it is at least `max_num_batched_tokens // num_requests`.
2. `token_budget` and `input_budget - draft_slots`.
3. `max_model_len - num_computed_tokens - num_sampled_tokens_per_step`. This stops spec decode from going past the model length.
4. `_mamba_block_aligned_split()` for hybrid models with Mamba layers and prefix caching. Chunks must end on block boundaries, so the SSM state can be cached there.
5. `_plan_encoder_inputs()` for multimodal requests (section 9). It can shrink the chunk to stop before an image that does not fit.
6. `_clip_prefill_chunk_end()`. It keeps a multi-token-prediction drafter's prefill lookahead window, and it respects `prefill_chunk_alignment`.

Some requests are skipped (not stopped) this step:
- `_needs_no_more_steps()` is true. Async scheduling: in-flight steps already reach `max_tokens`.
- `current_step < request.next_decode_eligible_step`. Pipeline parallelism plus async: a request decodes only every `pp_size` steps.
- `defer_prefills` is set and the request is a prefill chunk (DP prefill balancing).
- An encoder output for the request is still in transit (`_ec_transfer_pending()`).
- `num_new_tokens == 0` after clipping. The code uses `continue`, not `break`. The comment says this does not strictly follow FCFS and lets lower-priority requests run.

Then it calls `KVCacheManager.allocate_slots(request, num_new_tokens, num_lookahead_tokens=self.num_lookahead_tokens)`. The lookahead tokens are extra KV slots for drafters that write KV past the target tokens (for example EAGLE).

If `allocate_slots()` returns `None`, there is no free memory. The scheduler preempts in a loop:
- If the connector has pending block frees (`connector.has_pending_block_frees()`), stop trying. Memory will come back soon.
- Pick the victim. FCFS: `self.running[-1]`, the newest running request. PRIORITY: `max(self.running, key=(priority, arrival_time))`, the least important one.
- If the victim's blocks cannot be freed now (deferred free, see section 10), stop.
- With PRIORITY, the victim can be a request already scheduled earlier in this same loop. The code then rolls back its scheduled tokens, budgets, blocks, draft tokens and encoder inputs (`evict_uncomputed_blocks()`, `try_rollback_allocations()`).
- Call `_preempt_request(victim)` and try `allocate_slots()` again.
- If the victim is the current request itself, stop. It cannot be scheduled.

If allocation finally succeeds, the request goes into `scheduled_running_reqs`. The scheduler records `num_scheduled_tokens[req_id]`, subtracts the budgets, and records spec tokens and encoder inputs.

If it fails, the loop `break`s. One exception: under PRIORITY, if the request preempted itself, the loop `continue`s, because later requests have higher priority and may fit.

### 6. `schedule()` part 2 — admitting waiting requests

This part runs only if **no request was preempted** in part 1 and the state is not `PAUSED_ALL`. The reason: if memory was so short that a running request lost its blocks, admitting new work makes no sense.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Example step with a token budget of 2048. Part 1 gives three decodes 1 token each and a spec decode 1 plus 3. Part 2 gives a waiting 5000-token prompt a 2041-token chunk. A second waiting request gets nothing."><title>Example step with a token budget of 2048. Part 1 gives three decodes 1 token each and a spec decode 1 plus 3. Part 2 gives a waiting 5000-token prompt a 2041-token chunk. A second waiting request gets nothing.</title><desc>Running requests take their tokens first; waiting requests share what is left, and a long prompt gets only a chunk.</desc>
<text class="h" x="20" y="24">One step's token budget (example)</text>
<text class="s m" x="20" y="44">token_budget = 2048 (class default), not to scale</text>
<text class="s ok" x="76" y="72" text-anchor="middle">part 1</text>
<text class="s ac" x="296" y="72" text-anchor="middle">part 2: waiting</text>
<rect class="bxo" x="20" y="80" width="24" height="36"/><text class="s" x="32" y="103" text-anchor="middle">1</text>
<rect class="bxo" x="44" y="80" width="24" height="36"/><text class="s" x="56" y="103" text-anchor="middle">1</text>
<rect class="bxo" x="68" y="80" width="24" height="36"/><text class="s" x="80" y="103" text-anchor="middle">1</text>
<rect class="bxo" x="92" y="80" width="40" height="36"/><text class="s" x="112" y="103" text-anchor="middle">1+3</text>
<rect class="bxa" x="132" y="80" width="328" height="36"/><text class="s" x="296" y="103" text-anchor="middle">W1 prefill chunk: 2041</text>
<text class="s m" x="32" y="134" text-anchor="middle">R1</text><text class="s m" x="56" y="134" text-anchor="middle">R2</text><text class="s m" x="80" y="134" text-anchor="middle">R3</text><text class="s m" x="112" y="134" text-anchor="middle">R4</text>
<text class="s m" x="296" y="134" text-anchor="middle">W1: 5000-token prompt</text>
<text class="s" x="20" y="160">R1–R3: decode, 1 token each. R4: 1 + k, k = 3.</text>
<text class="s" x="20" y="182">W1 gets 2048 − 7 = 2041. Its other 2959 wait.</text>
<text class="s wa" x="20" y="204">W2 is not admitted: the budget is 0.</text>
<rect class="bxw" x="20" y="218" width="440" height="30" rx="5"/><text class="s" x="240" y="238" text-anchor="middle">Part 2 runs only if part 1 preempted nobody.</text>
</svg>
<figcaption>Running requests take their tokens first; waiting requests share what is left, and a long prompt gets only a chunk.</figcaption>
</figure>

Before the scan:
- If `cache_aware_admission_window > 0` (FCFS and prefix caching only), `_reorder_waiting_by_cached_prefix()` moves requests with a deeper cached prefix to the front of the window. It runs only when KV usage is at least `cache_aware_admission_threshold`.
- LoRA: `scheduled_loras` collects LoRA ids of all running requests. `waiting_lora_blocked()` is true if a new LoRA would exceed `max_loras`.

The scan loop:
1. Choose the queue. `kv_holding_waiting` first. Then `_next_waiting_queue()` picks `waiting` or `async_kv_waiting`, whichever head came first (by arrival time or priority). Under `PAUSED_NEW` only `kv_holding_waiting` is used.
2. If running is full (`num_running >= max_num_active_reqs`) or `token_budget <= 0`, the loop goes to "loads only" mode. In that mode it may still start async KV loads (only when `max_num_inflight_kv_loads` is set). Else it stops.
3. Peek the head. `_handle_blocked_waiting_request()` checks blocked statuses:
   - `WAITING_FOR_REMOTE_KVS`: proceed only if the load finished. Then `_update_waiting_for_remote_kv()` caches the loaded blocks and sets status back to `WAITING` (or `PREEMPTED`).
   - `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`: proceed only if the grammar is compiled. A compile error is recorded in `grammar_compile_error_reqs` and finished as an error later.
   - `WAITING_FOR_STREAMING_REQ`: never proceed.
   Not ready → `skip_request()` moves it to a per-step skip list and the scan continues.
4. Skip the request if it has deliverable stale output still in flight, or if LoRA blocks it.
5. **Prefix cache lookup** (only if `num_computed_tokens == 0`): `_get_local_prefix_cache_hit()` → `KVCacheManager.get_computed_blocks()`. It returns the cached blocks and `num_new_local_computed_tokens`.
6. **External KV lookup** (if a KV connector exists): `connector.get_num_new_matched_tokens(request, block_aligned_local)` returns `(ext_tokens, load_kv_async)`. `None` means "cannot decide yet", so the request is skipped. The scheduler then merges local and external hits (block alignment, partial tail, replay window).
7. `num_computed_tokens = local + external`. For a request that already has computed tokens (finished async load, streaming resume), the lookup is skipped.
8. If the request needs an async load but a load limit is reached, it waits at the head of its queue.
9. Compute `num_new_tokens`:
   - Async load: `num_new_tokens = 0`. Only blocks are allocated now.
   - DP prefill balancing says defer: `break`.
   - Else `num_new_tokens = request.num_tokens - num_computed_tokens`. It uses `num_tokens`, not `num_prompt_tokens`, because a preempted request also has output tokens to recompute.
10. **Spec-decode padding.** If spec decode is on with a fixed k, the request needs only 1 token (a full prefix hit), and no prefill was scheduled this step, then the scheduler pads it to `1 + num_spec_tokens` with `-1` draft tokens. This keeps all decode rows the same size, so a full CUDA graph can run. If the padded size does not fit the budget, it stops instead of scheduling an unpadded row.
11. Clip with `long_prefill_token_threshold` and the budgets.
12. **Chunked prefill off:** if `num_new_tokens > budget`, `break`. The prompt must fit whole.
13. Apply Mamba alignment, `_plan_encoder_inputs()` and `_clip_prefill_chunk_end()`, as for running requests. If the result is 0, skip the request (do not block others).
14. Call `allocate_slots()` with more arguments than for running requests:
    - `num_new_computed_tokens` and `new_computed_blocks` (prefix hit).
    - `num_external_computed_tokens` (connector hit).
    - `delay_cache_blocks=load_kv_async` (do not publish blocks to the prefix cache before the data arrives).
    - `num_encoder_tokens` (cross-attention blocks for encoder-decoder models).
    - `full_sequence_must_fit=self.scheduler_reserve_full_isl`. The whole prompt must fit, not only the first chunk. This stops over-admission.
    - `reserved_blocks` for async loads (blocks other in-flight prefills still need).
15. If allocation fails, `break` and set `stopped_on_kv`. There is no preemption for waiting requests.
16. KV connector: `connector.update_state_after_alloc(request, blocks, num_external_computed_tokens)` tells the connector which blocks to fill.
17. Async load: set status `WAITING_FOR_REMOTE_KVS`, set `num_computed_tokens`, keep it in the waiting side, `continue`.
18. Else: pop the request, append to `self.running`, add to `scheduled_new_reqs`, set status `RUNNING`, set `num_computed_tokens`, subtract budgets, record spec placeholders and encoder inputs.

After the scan, skipped requests go back to the **front** of their queues (`prepend_requests()`), so they keep their place.

### 7. Building `SchedulerOutput` and `_update_after_schedule()`

After both parts, `schedule()` builds the output:

- `scheduled_new_reqs`: `NewRequestData.from_request()` for each newly admitted request. It sends the full data once: prompt ids, `prefill_token_ids`, `mm_features`, sampling params, block ids, `num_computed_tokens`, LoRA. A **resumed preempted request is sent here again in full**, like a new one. The code comment: its blocks were freed and its worker state dropped at preemption.
- `scheduled_cached_reqs`: `_make_cached_request_data()` builds one `CachedRequestData` with lists. It sends only the diff: `new_block_ids`, `num_computed_tokens`, `num_output_tokens`. `new_token_ids` is filled only with pipeline parallelism without async scheduling. Otherwise the worker already has the sampled tokens.
- `num_scheduled_tokens`, `total_num_scheduled_tokens`.
- `scheduled_spec_decode_tokens`, `scheduled_encoder_inputs`.
- `finished_req_ids`: requests finished since the last step. Workers free their cached state.
- `preempted_req_ids`, `free_encoder_mm_hashes`, `new_block_ids_to_zero`, `kv_cache_block_copies` (copy-on-write), `mamba_prefill_checkpoints`.
- `num_spec_tokens_to_schedule` (dynamic spec decode picks k by batch size from `dynamic_sd_lookup`).
- `skip_drafts`: true when no scheduled request can use the next drafts (see `_drafts_unused()`).

Then connectors add their metadata: `connector.build_connector_meta()` → `kv_connector_metadata`; `ec_connector.build_connector_meta()` → `ec_connector_metadata`; `aux_output_connector.build_connector_meta()`.

Last, `_update_after_schedule()` moves the counters forward **before** the GPU runs:

```python
for req_id, n in scheduler_output.num_scheduled_tokens.items():
    request.num_computed_tokens += n
    request.num_in_flight_tokens += n
    request.is_prefill_chunk = request.num_computed_tokens < (
        request.num_tokens + request.num_output_placeholders)
```

The code comment gives the reason. The output already holds the old count for input preparation. Moving the counter now lets the next `schedule()` call give the next prefill chunk at once. Rejected draft tokens are subtracted later, in `update_from_output()`.

It also clears `finished_req_ids` and `reset_preempted_req_ids` by assigning new sets (not `.clear()`, which would change the output object).

### 8. Preemption and recompute

`_preempt_request()` is the only way a running request loses its memory. It:
1. Frees the KV blocks (`_free_request_blocks()`, maybe deferred).
2. Frees encoder cache references (`encoder_cache_manager.free()`).
3. Sets `status = PREEMPTED` and **`num_computed_tokens = 0`**.
4. Clears `spec_token_ids`.
5. Async scheduling: marks in-flight output as stale (`num_stale_output_tokens = num_in_flight_tokens`) and clears placeholders.
6. Increments `num_preemptions`.
7. Puts the request at the **front** of `self.waiting` (`prepend_request()`).

So vLLM v1 preemption is always **recompute**. There is no swap to CPU in this code. When the request comes back, the prefix cache often still holds its blocks (freed blocks stay cached until evicted). The lookup in step 6.5 then finds them, so the real recompute cost is often small. The prompt plus all generated tokens are re-prefilled from `request.num_tokens`.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="FCFS preemption: allocate_slots returns None, so the newest running request D is preempted. Its blocks are freed, status becomes PREEMPTED, num_computed_tokens becomes 0, and it goes to the front of the waiting queue."><title>FCFS preemption: allocate_slots returns None, so the newest running request D is preempted. Its blocks are freed, status becomes PREEMPTED, num_computed_tokens becomes 0, and it goes to the front of the waiting queue.</title><desc>When allocate_slots() fails, the newest running request loses its blocks and goes to the front of waiting with zero computed tokens.</desc>
<defs><marker id="vl03c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Preemption (FCFS): recompute, not swap</text>
<text class="s" x="20" y="70">running</text>
<rect class="bx" x="100" y="50" width="50" height="30"/><text x="125" y="70" text-anchor="middle">A</text>
<rect class="bx" x="150" y="50" width="50" height="30"/><text x="175" y="70" text-anchor="middle">B</text>
<rect class="bx" x="200" y="50" width="50" height="30"/><text x="225" y="70" text-anchor="middle">C</text>
<rect class="bxw" x="250" y="50" width="50" height="30"/><text x="275" y="70" text-anchor="middle">D</text>
<text class="s wa mono" x="275" y="98" text-anchor="middle">running[-1]</text>
<text class="s m" x="320" y="62">newest</text><text class="s m" x="320" y="78">admitted</text>
<text class="s mono" x="20" y="124">_preempt_request(D)</text>
<path class="lw" d="M275,104 C275,140 125,130 125,174" marker-end="url(#vl03c)"/>
<text class="s" x="20" y="198">waiting</text>
<rect class="bxw" x="100" y="178" width="50" height="30"/><text x="125" y="198" text-anchor="middle">D</text>
<rect class="bx" x="150" y="178" width="50" height="30"/><text x="175" y="198" text-anchor="middle">X</text>
<rect class="bx" x="200" y="178" width="50" height="30"/><text x="225" y="198" text-anchor="middle">Y</text>
<text class="s m" x="125" y="226" text-anchor="middle">front</text>
<rect class="bxw" x="290" y="138" width="170" height="80" rx="5"/>
<text class="s mono" x="300" y="160">status = PREEMPTED</text>
<text class="s mono" x="300" y="182">num_computed = 0</text>
<text class="s" x="300" y="204">KV blocks freed</text>
<rect class="bxo" x="20" y="244" width="440" height="50" rx="5"/>
<text class="s" x="240" y="264" text-anchor="middle">Re-admit D: prefix lookup often finds</text>
<text class="s" x="240" y="282" text-anchor="middle">its old blocks, so recompute is cheap.</text>
<text class="s m" x="20" y="318">PRIORITY: victim = max (priority, arrival_time)</text>
</svg>
<figcaption>When allocate_slots() fails, the newest running request loses its blocks and goes to the front of waiting with zero computed tokens.</figcaption>
</figure>

Stale output: under async scheduling, a step that was scheduled before the preemption may still return tokens. `update_from_output()` still appends those tokens (dropping them would change spec-decode acceptance), but does not apply rollbacks to the reset counters. The waiting scan skips such a request until the stale output drains. With `drop_stale_output` (used by `reset_prefix_cache()` and by connectors with `requires_kv_delivery`), the stale tokens are dropped.

### 9. Multimodal: the encoder budget and the encoder cache

Multimodal models (for example vision-language models) run an encoder on images first. The encoder output ("embeddings") replaces placeholder tokens in the prompt.

Two limits exist. Both come from `compute_mm_encoder_budget()` in `vllm/v1/core/encoder_cache_manager.py`, called by `MultiModalBudget` in `vllm/multimodal/encoder_budget.py`:
- **Encoder compute budget** (`max_num_encoder_input_tokens`): how many embeddings the encoder may produce in one step. At least the largest single item.
- **Encoder cache size** (`encoder_cache_size`): how many embeddings may stay in GPU memory. Default `max_num_batched_tokens`, raised to fit one largest item.

`_try_schedule_encoder_inputs()` decides per step. For a chunk `[num_computed_tokens, num_computed_tokens + num_new_tokens)` it looks at each multimodal item that overlaps the chunk (`get_mm_features_in_window()`):
- Already in the encoder cache (`check_and_update_cache()`): reuse it, add a reference.
- Same item twice in this step: mark as duplicate.
- Available from the encoder-cache connector (`ec_connector.has_cache_item()`): load it; it uses cache space but no compute budget.
- Else: `EncoderCacheManager.can_allocate()` checks the compute budget and cache space. It may evict unreferenced entries (oldest first, from the `freeable` `OrderedDict`).
- If it does not fit: the chunk stops just before the item (`num_new_tokens = start_pos - num_computed_tokens`). If the chunk already starts inside the item, `num_new_tokens = 0`. The code comment: encoder inputs are processed together, because the encoder usually uses bidirectional attention.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="A planned chunk overlaps an image item that does not fit the encoder budget or cache. The chunk is cut to stop at the image start. If the chunk starts inside the image, num_new_tokens is 0."><title>A planned chunk overlaps an image item that does not fit the encoder budget or cache. The chunk is cut to stop at the image start. If the chunk starts inside the image, num_new_tokens is 0.</title><desc>If an image in the chunk does not fit the encoder budget or cache, the chunk is cut to end where the image starts.</desc>
<text class="h" x="20" y="24">Chunk stops before an image</text>
<text class="s m" x="140" y="44" text-anchor="middle">num_computed</text>
<text class="s m" x="250" y="44" text-anchor="middle">start_pos</text>
<rect class="bxo" x="20" y="52" width="120" height="30"/><text class="s" x="80" y="72" text-anchor="middle">computed</text>
<rect class="bx" x="140" y="52" width="100" height="30"/><text class="s" x="190" y="72" text-anchor="middle">text</text>
<rect class="bxw" x="240" y="52" width="140" height="30"/><text class="s" x="310" y="72" text-anchor="middle">image item</text>
<rect class="bx" x="380" y="52" width="80" height="30"/><text class="s" x="420" y="72" text-anchor="middle">text</text>
<path class="ln dash" d="M140,100 H330"/><path class="ln" d="M140,95 V105 M330,95 V105"/><text class="s m" x="340" y="104">planned: n</text>
<path class="la" d="M140,118 H240 M240,113 V123 M140,113 V123"/><text class="s ac" x="250" y="122">n = start_pos − computed</text>
<text class="s wa" x="20" y="148">can_allocate() is False: no budget or room</text>
<line class="gr" x1="20" y1="162" x2="460" y2="162"/>
<text class="h" x="20" y="184">Chunk already inside the image</text>
<text class="s m" x="260" y="202" text-anchor="middle">num_computed</text>
<rect class="bxo" x="20" y="208" width="180" height="30"/><text class="s" x="110" y="228" text-anchor="middle">computed</text>
<rect class="bxw" x="200" y="208" width="180" height="30"/>
<rect class="bxo" x="200" y="208" width="60" height="30"/>
<text class="s" x="320" y="228" text-anchor="middle">image item</text>
<rect class="bx" x="380" y="208" width="80" height="30"/>
<text class="s wa" x="20" y="260">→ num_new_tokens = 0, skip this step</text>
<text class="s m" x="20" y="282">The encoder runs on a whole item at once.</text>
</svg>
<figcaption>If an image in the chunk does not fit the encoder budget or cache, the chunk is cut to end where the image starts.</figcaption>
</figure>

`disable_chunked_mm_input=True` forbids a chunk that covers only part of an item.

`_plan_encoder_inputs()` wraps the call in `encoder_cache_manager.plan_evictions()`. Evictions are only "planned" first. They are committed in `_allocate_encoder_inputs()` → `commit_evictions()` only when the request is really scheduled.

The cache is reference counted. `EncoderCacheManager.cached` maps `mm_hash → set of request ids`. When the set becomes empty, the entry moves to `freeable` but stays in memory. It can serve the same image in a later request. `_free_encoder_inputs()` drops a request's reference once its decoder tokens are past the item (`start_pos + num_tokens <= num_computed_tokens - num_output_placeholders`). Real evictions are reported to workers in `SchedulerOutput.free_encoder_mm_hashes`.

`EncoderDecoderCacheManager` is a simpler version for encoder-decoder models (for example Whisper). It is used only for scheduling, not for cross-request reuse.

### 10. KV connector hooks (disaggregated prefill, offloading)

A KV connector moves KV cache between instances or to other storage. The scheduler-side connector is made with `KVConnectorFactory.create_connector(role=KVConnectorRole.SCHEDULER)` in `__init__()`. The scheduler calls it at these points:

| Hook | Where | Purpose |
|---|---|---|
| `bind_kv_cache_manager()` | `__init__()` | Give the connector access to the KV cache manager. |
| `on_new_request()` | `add_request()` | Record the request before it is queued. |
| `may_load_async()` | `_enqueue_waiting_request()` | Choose `async_kv_waiting`. |
| `get_num_new_matched_tokens()` | waiting scan | How many extra prompt tokens can be loaded, and whether async. |
| `update_state_after_alloc()` | waiting scan | Tell the connector which blocks to fill. |
| `has_pending_block_frees()` | running loop | Avoid preemption if memory will come back soon. |
| `build_connector_meta()` | end of `schedule()` | Pack all load/save work for workers. |
| `update_connector_output()` | `_update_from_kv_xfer_finished()` | Read finished sends and receives. |
| `request_finished()` / `request_finished_all_groups()` | `_connector_finished()` | Decide whether to delay freeing blocks (a send is still running); return `kv_transfer_params`. |
| `take_events()`, `get_kv_connector_stats()` | `update_from_output()` | Events and metrics. |

Async load path: the request gets blocks, status `WAITING_FOR_REMOTE_KVS`, and `num_computed_tokens` set to the loaded count. Workers report `finished_recving`. Then `_update_from_kv_xfer_finished()` adds the id to `finished_recving_kv_req_ids`. On the next scan, `_update_waiting_for_remote_kv()` caches the blocks. If the whole prompt was loaded, it sets `num_computed_tokens = num_tokens - 1`, so one token is recomputed to get logits for sampling.

Load failures: `kv_transfer_config.kv_load_failure_policy` decides. With `"recompute"`, `_handle_failed_recving()` and `_handle_invalid_blocks()` roll `num_computed_tokens` back to the valid prefix and recompute. With `"fail"`, the requests finish with `FINISHED_ERROR`.

Deferred block free: with more than one batch in flight (`max_concurrent_batches > 1`) and a KV consumer or a connector with unordered loads, a freed block may still be written by a running GPU step. Then `defer_block_free=True`. Freed blocks go to `deferred_frees` with a step "fence". `update_from_output()` increments `processed_step_seq` and `_drain_deferred_frees()` returns blocks only after their step is done.

### 11. Scheduling policies and admission controls

**FCFS** (`--scheduling-policy fcfs`, the default):
- Waiting queue is a deque in arrival order.
- Preemption victim is `self.running[-1]` (most recently admitted).
- A preempted request goes to the front of `waiting`, so it is admitted again first.

**PRIORITY** (`--scheduling-policy priority`):
- Waiting queue is a heap ordered by `(priority, arrival_time, request_id)`.
- Preemption victim is the running request with the largest `(priority, arrival_time)`.
- Same-step rollback of an already scheduled victim is supported.
- Note: the running loop does not reorder `self.running` by priority. Priority affects admission order and victim choice. (The running list order is admission order.)

Other admission controls in this scope:
- `watermark`: passed to `KVCacheManager`. A fraction of blocks kept free when admitting waiting or preempted requests.
- `scheduler_reserve_full_isl`: whole prompt must fit before admission.
- `cache_aware_admission_window` / `cache_aware_admission_threshold`: prefix-aware reordering (FCFS only).
- `prefill_schedule_interval`: the engine core's `_should_throttle_prefills()` passes `throttle_prefills=True` on steps between multiples. Prefill chunks then wait, decodes still run. Throttling is skipped if the last release was capacity-bound (`prefill_capacity_bound`).
- `enable_prefill_hold`: `PrefillHold` replaces `throttle_prefills`. Every DP rank reports a `_RankRow` (decodes, queued prefill, period). All ranks run the same `PrefillHoldPolicy.update()`, so they hold or release together. It fits a cost model `extra_ms(M, S) = F + a*M + b*S` and uses a ski-rental rule, with a maximum wait `prefill_hold_max_wait`.
- `pp_microbatch_min_tokens`: `PPMicrobatchCap.apply()` caps `token_budget` at `max(min_tokens, cdiv(prefill_backlog, pp_size)) + decode_tokens`. A light prefill load is then split into chunks that fill every pipeline stage.
- `max_num_inflight_kv_loads`, `max_async_kv_loads_per_step`: bound async KV loads.
- `PauseState`: `PAUSED_NEW` lets running and block-holding requests continue; `PAUSED_ALL` schedules nothing.

### 12. `update_from_output()` — after the GPU step

`update_from_output(scheduler_output, model_runner_output)` runs once per scheduled step, in order. Main steps:

1. Handle KV connector results first: checksum failures, `failed_recving`, `invalid_block_ids`, M-RoPE deltas.
2. For each `req_id` in `num_scheduled_tokens`:
   - Subtract `num_in_flight_tokens`. Drain any stale share.
   - Skip failed-load requests and requests that already finished (aborted while the GPU ran).
   - Read `sampled_token_ids[req_index]`. A prefill chunk that is not final returns an empty list.
   - **Spec decode accept/reject.** `num_accepted = len(generated) - num_sampled_tokens_per_step` and `num_rejected = len(scheduled_spec) - num_accepted`. Then `num_computed_tokens -= num_rejected` (and placeholders, in async mode). Record `SpecDecodingStats`.
   - Free encoder inputs that are now behind the computed range.
   - `_update_request_with_output()`: append tokens one by one with `request.append_output_token_ids()`, and call `check_stop()` after each. On stop, trim extra tokens and fix `num_computed_tokens`.
   - Pooling models stop as soon as there is a pooler output. Encoder-only instances stop when the prompt is consumed.
   - `structured_output_manager.accept_tokens()` advances the grammar. If the grammar rejects a token, the request ends with `FINISHED_ERROR`.
   - On stop: `_handle_stopped_request()`. A resumable (streaming-input) request goes to `WAITING_FOR_STREAMING_REQ` or starts its next queued chunk. Others are finished by `_free_request()`, which calls the connectors, frees encoder cache and KV blocks (maybe delayed for a KV send), and adds the id to `finished_req_ids`.
   - Make an `EngineCoreOutput` (new token ids, finish reason, logprobs, stats, `kv_transfer_params`) per client.
3. Remove stopped requests from `self.running` with `remove_all()`.
4. Finish error requests (grammar compile errors, encoder-cache mismatches, failed loads with `fail` policy).
5. `_update_from_kv_xfer_finished()`: finished receives become schedulable; finished sends free blocks.
6. Collect and publish KV cache events. Build `SchedulerStats` with `make_stats()`.

`check_stop()` in `utils.py` checks, in this order: `eos_token_id`, `stop_token_ids_set`, `num_tokens >= max_model_len` or `num_output_tokens >= max_tokens` (→ `FINISHED_LENGTH_CAPPED`), then `min_tokens`, then repetition detection (→ `FINISHED_REPETITION`). Stop **strings** are not checked here. The frontend detects them after detokenizing, and calls `finish_requests()` (stated in the `SchedulerInterface.finish_requests()` docstring).

`finish_requests()` is also the abort path. It removes requests from all queues and calls `_free_request()`.

### 13. Speculative decoding in the budget

Spec decode uses a fast drafter to guess k tokens. The target model checks all k in one step.

- The drafter's guesses arrive in `request.spec_token_ids`. Sync mode: `update_draft_token_ids()` sets them after each step (and drops them for prefill chunks). `StructuredOutputManager.trim_spec_tokens()` cuts drafts that break the grammar.
- Because `num_tokens_with_spec` includes the drafts, the running loop gives `1 + k` tokens to a decode request automatically.
- The scheduled drafts are `num_new_tokens + num_computed_tokens - num_tokens - num_output_placeholders`. If the budget allows fewer, the list is cut. They go into `scheduled_spec_decode_tokens`. Then `request.spec_token_ids` is cleared.
- `num_lookahead_tokens` extra KV slots are reserved in `allocate_slots()` for drafters with their own KV.
- `input_budget` also pays `draft_slots` per request.
- After the step, rejected drafts roll back `num_computed_tokens` (section 12). Their KV slots stay allocated and are overwritten later.
- New decode requests can be padded to `1 + k` with `-1` drafts (section 6, step 10).
- `_drafts_unused()` and `skip_drafts` let the model runner skip drafting when no request can use the drafts (a non-final prefill chunk, or a request that reaches `max_tokens` in this step).
- `dynamic_sd_lookup` (from `num_speculative_tokens_per_batch_size`) picks k by batch size and puts it in `num_spec_tokens_to_schedule`.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Worked example with k equal 3 drafts. schedule gives 4 tokens and moves num_computed from 99 to 103. The GPU returns 2 tokens, so 1 draft is accepted and 2 rejected. update_from_output sets num_computed to 101 and num_tokens to 102."><title>Worked example with k equal 3 drafts. schedule gives 4 tokens and moves num_computed from 99 to 103. The GPU returns 2 tokens, so 1 draft is accepted and 2 rejected. update_from_output sets num_computed to 101 and num_tokens to 102.</title><desc>The counter moves forward at schedule time, then rejected drafts are taken back after the GPU step.</desc>
<defs><marker id="vl03d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Spec decode counters (example, k = 3)</text>
<text class="s m" x="20" y="46">start: num_tokens = 100, num_computed = 99</text>
<rect class="bxa" x="20" y="58" width="440" height="62" rx="5"/>
<text class="mono ac" x="32" y="78">schedule()</text>
<text class="s" x="32" y="96">need = 100 + 3 − 99 = 4 (1 + 3 drafts)</text>
<text class="s" x="32" y="112">num_computed: 99 → 103, before the GPU runs</text>
<path class="ln" d="M240,120 V136" marker-end="url(#vl03d)"/>
<rect class="bx" x="20" y="138" width="440" height="62" rx="5"/>
<text class="mono" x="32" y="158">GPU: verify drafts</text>
<text class="s" x="32" y="176">2 tokens out: 1 accepted draft + 1 new</text>
<text class="s" x="32" y="192">accepted = 2 − 1 = 1, rejected = 3 − 1 = 2</text>
<path class="ln" d="M240,200 V216" marker-end="url(#vl03d)"/>
<rect class="bxo" x="20" y="218" width="440" height="62" rx="5"/>
<text class="mono ok" x="32" y="238">update_from_output()</text>
<text class="s" x="32" y="256">num_computed: 103 − 2 = 101</text>
<text class="s" x="32" y="272">num_tokens: 100 + 2 = 102</text>
<text class="s m" x="20" y="304">Next step needs 102 − 101 = 1 (+ new drafts).</text>
<text class="s m" x="20" y="324">Rejected slots stay allocated, overwritten later.</text>
</svg>
<figcaption>The counter moves forward at schedule time, then rejected drafts are taken back after the GPU step.</figcaption>
</figure>

### 14. Async scheduling

With async scheduling the CPU plans step N+1 while the GPU runs step N. The scheduler does not yet know the token that step N will sample. `AsyncScheduler._update_after_schedule()` solves this with placeholders:

```python
for req_id in scheduler_output.num_scheduled_tokens:
    if request.is_prefill_chunk: continue
    request.num_output_placeholders += num_sampled_tokens_per_step + num_spec
    request.num_output_placeholder_steps += 1
    request.spec_token_ids = [-1] * scheduler_output.num_spec_tokens_to_schedule
    request.next_decode_eligible_step = current_step + decode_stagger
```

- `num_output_placeholders` counts tokens that will exist after in-flight steps. `schedule()` adds it to the need: `num_tokens_with_spec + num_output_placeholders - num_computed_tokens`. So a decode request can be scheduled again before its previous token is known.
- `spec_token_ids` are `-1` placeholders. The worker fills real draft ids on the GPU side. The engine core may call `update_draft_token_ids_in_output()` when structured output needs the real drafts.
- `update_from_output()` subtracts placeholders as real tokens arrive.
- `decode_stagger = pipeline_parallel_size` (XPU can set it to 1). With PP, a request decodes only every `pp_size` steps.
- `_needs_no_more_steps()` stops scheduling extra steps for a request that will surely reach `max_tokens`.
- Structured output with async scheduling: if a request still has placeholders, `pending_structured_output_tokens` is set. The engine core then defers sampling of that step (`deferred_step`) until the earlier output is processed, because the grammar needs the real previous tokens.
- The number of steps in flight is `max_concurrent_batches = pp_size + async_scheduling_depth - 1` (in `vllm/config/vllm.py`).

### 15. Structured output interplay

- New request with a grammar → status `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`. The waiting scan skips it until the grammar is ready.
- `_update_after_schedule()` sets `has_structured_output_requests` when a structured request is scheduled and is not a prefill chunk.
- `get_grammar_bitmask()` lists those requests and calls `structured_output_manager.grammar_bitmask(requests, ids, scheduled_spec_decode_tokens)`. It returns a `GrammarOutput` (ids + `int32` bitmask). The sampler masks forbidden tokens.
- `update_from_output()` calls `accept_tokens()` to move the grammar state forward.
- `update_draft_token_ids()` calls `trim_spec_tokens()`.

### 16. Small subclasses

- `PrefixLMScheduler` (`prefix_lm_scheduler.py`): for PrefixLM models, a prompt's prefix uses bidirectional attention. So the KV of each prefix token depends on the whole prefix. `_salt_by_kind()` salts the `cache_salt` with a SHA-256 digest of the prefix and recomputes block hashes. `_get_local_prefix_cache_hit()` caps the hit at the prefix length. `__new__()` picks `PrefixLMAsyncScheduler` when async scheduling is on.
- `DiffusionScheduler` (`diffusion_scheduler.py`): for diffusion language models, the "spec tokens" are the canvas. `num_sampled_tokens_per_step` is 0 for these models (set in `Scheduler.__init__()`). It holds prompt scores until the first canvas output and cuts draft lists to the canvas width. `DiffusionAsyncScheduler.schedule()` delays a read-only request whose denoise steps are all in flight.

## Key data structures

### `Request` (main scheduler fields) — `vllm/v1/request.py`

| Field | Meaning |
|---|---|
| `request_id`, `client_index` | Id and which frontend it came from. |
| `priority`, `arrival_time` | Used by the priority queue and preemption. |
| `status: RequestStatus` | Current state (see state diagram). |
| `prompt_token_ids`, `_all_token_ids`, `_output_token_ids` | Token storage. `all_token_ids` / `output_token_ids` are read-only `ConstantList` views. |
| `num_prompt_tokens` | Prompt length. |
| `num_computed_tokens` | Tokens with KV ready (optimistic; includes in-flight). |
| `spec_token_ids` | Draft tokens waiting for verification. |
| `num_output_placeholders`, `num_output_placeholder_steps` | Async scheduling: pending outputs and steps. |
| `num_in_flight_tokens` | Tokens scheduled but not processed. |
| `num_stale_output_tokens`, `drop_stale_output` | Output from before a preemption. |
| `next_decode_eligible_step` | PP + async decode cadence. |
| `is_prefill_chunk` | True if the last chunk was not the end of the prefill. |
| `max_tokens` | From `SamplingParams.max_tokens`; 1 for pooling. |
| `mm_features` | Multimodal items with positions (`mm_position.offset`, `length`). |
| `block_hashes` | Prefix-cache hashes of full blocks. |
| `num_preemptions` | How many times preempted. |
| `kv_transfer_params`, `ec_transfer_params` | Connector parameters from `extra_args`. |
| `structured_output_request` | Grammar state, or None. |
| `resumable`, `streaming_queue` | Streaming-input sessions. |
| `shared_prefix_boundary`, `replay_start` | Hybrid / sliding-window cache helpers. |

### `SchedulerOutput` — `vllm/v1/core/sched/output.py`

| Field | Meaning |
|---|---|
| `scheduled_new_reqs: list[NewRequestData]` | Full data for newly admitted or resumed requests. |
| `scheduled_cached_reqs: CachedRequestData` | Diffs for requests the worker already knows. |
| `num_scheduled_tokens: dict[str, int]` | Tokens per request this step. |
| `total_num_scheduled_tokens` | Sum of the above. |
| `scheduled_spec_decode_tokens: dict[str, list[int]]` | Drafts to verify per request. |
| `scheduled_encoder_inputs: dict[str, list[int]]` | Which multimodal items to encode now. |
| `finished_req_ids: set[str]` | Finished since the last step. |
| `free_encoder_mm_hashes: list[str]` | Encoder cache entries evicted. |
| `encoder_input_updates` | Release CPU payloads of consumed inputs. |
| `preempted_req_ids` | Preempted since last step (model runner v2). |
| `has_structured_output_requests`, `pending_structured_output_tokens`, `has_structured_output_spec_decode` | Structured-output flags for the engine core. |
| `kv_connector_metadata`, `ec_connector_metadata`, `aux_output_connector_metadata` | Opaque connector work. |
| `has_sync_kv_loads`, `has_pending_kv_transfers` | Connector flags for workers. |
| `new_block_ids_to_zero`, `kv_cache_block_copies`, `mamba_prefill_checkpoints` | Block-level work before the forward pass. |
| `num_spec_tokens_to_schedule`, `skip_drafts` | Spec decode control. |
| `iteration_details: IterationDetails` | Prefill/decode counts for logging and profiling. |

### `NewRequestData` and `CachedRequestData`

| `NewRequestData` | `CachedRequestData` (lists, one entry per request) |
|---|---|
| `req_id`, `prompt_token_ids`, `prefill_token_ids` | `req_ids` |
| `mm_features`, `sampling_params`, `pooling_params`, `lora_request` | `new_token_ids` (PP without async only) |
| `block_ids: tuple[list[int], ...]` (one list per KV cache group) | `new_block_ids` (blocks to append, or None) |
| `num_computed_tokens` | `num_computed_tokens` |
| `prompt_embeds`, `prompt_embeds_offset`, `replay_start` | `num_output_tokens` |

### `Scheduler` main state

| Attribute | Meaning |
|---|---|
| `running`, `waiting`, `kv_holding_waiting`, `async_kv_waiting`, `deferred_waiting` | Queues (section 3). |
| `requests` | All live requests. |
| `kv_cache_manager: KVCacheManager` | Block allocator and prefix cache. |
| `encoder_cache_manager` | Encoder output bookkeeping. |
| `structured_output_manager` | Grammar handling. |
| `connector`, `ec_connector`, `aux_output_connector` | Optional connectors. |
| `max_num_running_reqs`, `max_num_active_reqs`, `max_num_scheduled_tokens` | Limits. |
| `max_num_encoder_input_tokens` | Encoder compute budget. |
| `num_spec_tokens`, `num_lookahead_tokens`, `num_prefill_lookahead` | Spec-decode sizes. |
| `finished_req_ids`, `reset_preempted_req_ids` | Sent in the next output. |
| `deferred_frees`, `sched_step_seq`, `processed_step_seq` | Fenced block freeing. |

### `EncoderCacheManager` — `vllm/v1/core/encoder_cache_manager.py`

| Field | Meaning |
|---|---|
| `cache_size`, `num_free_slots`, `num_freeable_slots` | Capacity in embeddings. |
| `cached: dict[mm_hash, set[req_id]]` | Who uses each entry. |
| `num_embeds_by_hash` | Size of each entry. |
| `freeable: OrderedDict[mm_hash, int]` | Unreferenced entries, oldest first (eviction order). |
| `freed: list[mm_hash]` | Evicted since last output. |
| `request_cached_ids` | Input ids each request holds. |

## Pseudocode

Simplified. Many branches (Mamba alignment, replay window, LoRA, pause states, DP hold, PP cap, stats) are removed.

### `Scheduler.schedule()`

```python
def schedule(self) -> SchedulerOutput:
    token_budget = self.max_num_scheduled_tokens
    input_budget = self.max_num_batched_tokens
    scheduled_new, scheduled_running, preempted = [], [], []
    num_sched, new_blocks_of, spec_of, enc_of = {}, {}, {}, {}

    # ---- 1. RUNNING requests ----
    i = 0
    while i < len(self.running) and token_budget > 0:
        req = self.running[i]
        n = req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens
        n = min(n, long_prefill_cap, token_budget, input_budget - draft_slots,
                max_model_len - req.num_computed_tokens - 1)
        enc_inputs, n = self.try_schedule_encoder_inputs(req, req.num_computed_tokens, n)
        if n == 0:
            i += 1; continue                       # skip, do not block others
        while (blocks := self.kv_cache_manager.allocate_slots(req, n, lookahead)) is None:
            victim = self.running.pop() if FCFS else pop_lowest_priority(self.running)
            self._preempt_request(victim)          # free blocks, computed=0, to waiting front
            preempted.append(victim)
            if victim is req:
                break
        if blocks is None:
            break                                  # no memory: stop the running loop
        scheduled_running.append(req)
        num_sched[req.id] = n; new_blocks_of[req.id] = blocks
        token_budget -= n; input_budget -= n + draft_slots
        if req.spec_token_ids:
            spec_of[req.id] = req.spec_token_ids[: n + req.num_computed_tokens - req.num_tokens]
            req.spec_token_ids = []
        if enc_inputs: enc_of[req.id] = enc_inputs
        i += 1

    # ---- 2. WAITING requests (only if nobody was preempted) ----
    while not preempted and self.waiting and token_budget > 0 \
            and len(self.running) < self.max_num_active_reqs:
        req = self.waiting.peek_request()
        if not self._handle_blocked_waiting_request(req):   # grammar / remote KV / streaming
            skip(req); continue
        if req.num_computed_tokens == 0:
            cached_blocks, n_local = self.kv_cache_manager.get_computed_blocks(req)
            n_ext, load_async = connector.get_num_new_matched_tokens(req, n_local)
            computed = n_local + n_ext
        else:
            cached_blocks, n_local, n_ext, load_async = empty, 0, 0, False
            computed = req.num_computed_tokens
        n = 0 if load_async else req.num_tokens - computed
        if not load_async:
            if not chunked_prefill and n > token_budget:
                break
            n = min(n, long_prefill_cap, token_budget)
            enc_inputs, n = self.try_schedule_encoder_inputs(req, computed, n)
            if n == 0:
                skip(req); continue
        blocks = self.kv_cache_manager.allocate_slots(
            req, n, n_local, cached_blocks, lookahead, n_ext,
            delay_cache_blocks=load_async, full_sequence_must_fit=reserve_full_isl)
        if blocks is None:
            break                                  # no preemption for waiting requests
        connector.update_state_after_alloc(req, blocks, n_ext)
        if load_async:
            req.status = WAITING_FOR_REMOTE_KVS; req.num_computed_tokens = computed
            skip(req); continue
        self.waiting.pop_request(); self.running.append(req)
        req.status = RUNNING; req.num_computed_tokens = computed
        scheduled_new.append(req); num_sched[req.id] = n
        token_budget -= n; input_budget -= n + draft_slots

    out = SchedulerOutput(
        scheduled_new_reqs=[NewRequestData.from_request(r, ...) for r in scheduled_new],
        scheduled_cached_reqs=self._make_cached_request_data(scheduled_running, ...),
        num_scheduled_tokens=num_sched, scheduled_spec_decode_tokens=spec_of,
        scheduled_encoder_inputs=enc_of, finished_req_ids=self.finished_req_ids, ...)
    out.kv_connector_metadata = connector.build_connector_meta(out)
    self._update_after_schedule(out)               # num_computed_tokens += n
    return out
```

### `_preempt_request()`

```python
def _preempt_request(self, req):
    self.kv_cache_manager.free(req)         # blocks stay in prefix cache until evicted
    self.encoder_cache_manager.free(req)
    req.status = RequestStatus.PREEMPTED
    req.num_computed_tokens = 0             # recompute, not swap
    req.spec_token_ids = []
    req.num_stale_output_tokens = req.num_in_flight_tokens   # async: in-flight output is stale
    req.num_output_placeholders = 0
    req.num_preemptions += 1
    self.waiting.prepend_request(req)       # first in line next time
    self.reset_preempted_req_ids.add(req.request_id)
```

### `update_from_output()`

```python
def update_from_output(self, sched_out, runner_out):
    outputs = defaultdict(list)
    for req_id, n_sched in sched_out.num_scheduled_tokens.items():
        req = self.requests.get(req_id)
        if req is None or req.is_finished():
            continue                                   # aborted during the step
        req.num_in_flight_tokens -= n_sched
        new_ids = runner_out.sampled_token_ids[runner_out.req_ids.index(req_id)]
        spec = sched_out.scheduled_spec_decode_tokens.get(req_id)
        if spec:
            accepted = len(new_ids) - 1
            req.num_computed_tokens -= len(spec) - accepted   # undo rejected drafts
        stopped = False
        for k, tok in enumerate(new_ids, 1):
            req.append_output_token_ids(tok)
            if check_stop(req, self.max_model_len):           # EOS, stop id, length, repetition
                del new_ids[k:]; stopped = True; break
        if new_ids and not self.structured_output_manager.accept_tokens(req, new_ids):
            req.status = RequestStatus.FINISHED_ERROR; stopped = True
        if stopped:
            self.running.remove(req)
            self._free_request(req)            # connector hook, free KV + encoder cache
        if new_ids or stopped:
            outputs[req.client_index].append(EngineCoreOutput(req_id, new_ids,
                                             finish_reason=req.get_finished_reason()))
    self._update_from_kv_xfer_finished(runner_out.kv_connector_output)
    return {c: EngineCoreOutputs(outputs=o) for c, o in outputs.items()}
```

### Encoder input check

```python
def try_schedule_encoder_inputs(self, req, computed, n):
    to_encode = []
    for i, item in items_overlapping(req.mm_features, computed, computed + n):
        if self.encoder_cache_manager.check_and_update_cache(req, i):
            continue                                       # already encoded, reuse
        if not self.encoder_cache_manager.can_allocate(req, i, enc_budget, planned):
            n = item.offset - computed if computed < item.offset else 0
            break                                          # stop chunk before the image
        enc_budget -= item.num_embeds
        to_encode.append(i)
    return to_encode, n
```

## Knobs

All `SchedulerConfig` fields are in `vllm/config/scheduler.py`. CLI flags are defined in `vllm/engine/arg_utils.py`.

| Knob (CLI flag) | Default | Effect | Read in |
|---|---|---|---|
| `max_num_batched_tokens` (`--max-num-batched-tokens`) | class default 2048; real default set in `EngineArgs` | `input_budget`; also default of the token budget, encoder budget and encoder cache size | `Scheduler.schedule()`, `__post_init__()` |
| `max_num_scheduled_tokens` (`--max-num-scheduled-tokens`) | None → `max_num_batched_tokens` | `token_budget` per step | `Scheduler.__init__()` |
| `max_num_seqs` (`--max-num-seqs`) | 128 (class default) | Max running requests (runner slots) | `Scheduler.__init__()` |
| `max_num_active_seqs` (`--max-num-active-seqs`) | None → `max_num_seqs` | Admission limit into RUNNING | waiting scan |
| `enable_chunked_prefill` (`--enable-chunked-prefill`) | True (class default) | Allow splitting prompts; off → prompt must fit in one step | waiting scan |
| `long_prefill_token_threshold` (`--long-prefill-token-threshold`) | 0 (off) | Cap tokens per request per step | `_effective_long_prefill_threshold()` |
| `long_prefill_token_threshold_adaptive` | False | Floor the cap at fair share | same |
| `policy` (`--scheduling-policy`) | `"fcfs"` | FCFS or PRIORITY queue and victim choice | `Scheduler.__init__()`, preemption |
| `scheduler_cls` (`--scheduler-cls`) | None | Custom scheduler class | `get_scheduler_cls()` |
| `async_scheduling` (`--async-scheduling`) | None (resolved later) | Use `AsyncScheduler` | `get_scheduler_cls()` |
| `async_scheduling_depth` (`--async-scheduling-depth`) | 2 | Steps in flight | `VllmConfig.max_concurrent_batches` |
| `disable_chunked_mm_input` (`--disable-chunked-mm-input`) | False | Never split a multimodal item | `_try_schedule_encoder_inputs()` |
| `encoder_cache_size` (`--encoder-cache-size`) | None → `max_num_batched_tokens` | Encoder cache capacity | `compute_mm_encoder_budget()` |
| `scheduler_reserve_full_isl` (`--scheduler-reserve-full-isl`) | True | Whole prompt must fit at admission | `allocate_slots(full_sequence_must_fit=...)` |
| `watermark` (`--watermark`) | 0.0 | Keep a fraction of blocks free at admission | `KVCacheManager` |
| `cache_aware_admission_window` / `_threshold` | 0 / 0.5 | Prefix-aware reordering | `_reorder_waiting_by_cached_prefix()` |
| `prefill_schedule_interval` (`--prefill-schedule-interval`) | 1 | Prefill only every N steps | `EngineCore._should_throttle_prefills()` |
| `enable_prefill_hold`, `prefill_hold_ttft_weight`, `prefill_hold_max_wait` | False, 1.0, 1.0 | Cross-DP prefill hold | `PrefillHold` |
| `pp_microbatch_min_tokens` (`--pp-microbatch-min-tokens`) | 4096 | PP chunk sizing | `PPMicrobatchCap` |
| `max_num_inflight_kv_loads`, `max_async_kv_loads_per_step` | None | Async KV load limits | waiting scan, `_admits_inflight_kv_load()` |
| `max_num_queued_reqs`, `max_num_queued_tokens` | None | 503 rejection in the API server (not in this scheduler) | API server (not in scope) |
| `stream_interval` | 1 | Output streaming granularity | not read by `Scheduler` (frontend) |
| `kv_transfer_config.kv_load_failure_policy` | `"fail"` (`vllm/config/kv_transfer.py`) | `"recompute"` or `"fail"` on bad KV loads | `Scheduler.__init__()` |
| `VLLM_XPU_PP_MICROBATCH` (env) | — | On XPU, off → `decode_stagger = 1` | `AsyncScheduler.__init__()` |

Validation in `SchedulerConfig.verify_max_model_len()`: without chunked prefill, `max_num_batched_tokens >= max_model_len`; always `max_num_batched_tokens >= max_num_seqs`; `max_num_active_seqs <= max_num_seqs`. For encoder-decoder models, `__post_init__()` turns off chunked prefill and sets `disable_chunked_mm_input=True`.

## How it connects

**Receives from:**
- **Engine core** (`vllm/v1/engine/core.py`): `add_request()`, `finish_requests()` (aborts, stop strings), `schedule()`, `update_from_output()`, `update_draft_token_ids()`, `set_pause_state()`, `reset_prefix_cache()`, DP state (`collect_dp_state()`, `update_dp_state()`).
- **Input processing**: tokenized `Request` objects, built with `Request.from_engine_core_request()`, with block hashes.
- **Model runner / workers**: `ModelRunnerOutput` with sampled tokens, drafted/verified counts, pooler outputs, logprobs, `kv_connector_output`, `ec_connector_output`.
- **Structured output manager**: grammar compile state, bitmasks, token acceptance.

**Gives to:**
- **KV cache manager** (`vllm/v1/core/kv_cache_manager.py`): `get_computed_blocks()`, `allocate_slots()`, `free()`, `cache_blocks()`, `evict_uncomputed_blocks()`. The scheduler decides *how many tokens*; the KV cache manager decides *which blocks*.
- **Workers / model runner**: `SchedulerOutput` (new and cached request data, block ids, spec tokens, encoder inputs, finished ids). The model runner builds the input batch from it.
- **KV and EC connectors**: matching, allocation notices, `build_connector_meta()`, finish hooks.
- **Frontend (output processor)**: `EngineCoreOutputs` per client, with new tokens, finish reasons, stats (`SchedulerStats` from `make_stats()`).
- **Metrics / events**: KV cache events (`KVEventBatch`), EC events, spec-decode stats, iteration details.

## Not confirmed

- The real default values of `max_num_batched_tokens`, `max_num_seqs`, `enable_chunked_prefill` and `async_scheduling` for a normal server are set in `EngineArgs` and platform hooks, not in `SchedulerConfig`. I did not trace them; the class defaults in the table are from `vllm/config/scheduler.py` only.
- I did not read the full body of `KVCacheManager.allocate_slots()`. Its role (return `None` when blocks do not fit, honor `watermark`, `full_sequence_must_fit`, `reserved_blocks`) is from its signature and docstring only. Details belong to the KV cache manager section.
- The exact eviction behavior of freed blocks (that a preempted request often gets its old blocks back as a prefix hit) follows from the prefix-cache design; I did not trace the block pool code in this section.
- Detailed math of `PrefillHoldPolicy._learn()` and `_Cost3D.update()` (online weighted least squares) was not read line by line.
- `reset_prefix_cache()`, `_update_request_as_session()` and the DSV4.1 "bounded replay" paths were only skimmed.
