# vLLM V1 Engine and Model Runner V2 — Deep-Dive Report

**Scope:** vLLM V1 engine + Model Runner V2 (MRV2). Checkout commit `e57bb4a`
(2026-10-14), repo `<local checkout>/vllm`, package `<local checkout>/vllm/vllm`.
**Method:** one agent deep-dive per area (notes in `notes/`), synthesis of
cross-module contracts (`synthesis/`), then this report.
**Language:** Simplified Technical English per ASD-STE100.
**Date:** 2026-10-15.

## Table of contents

1. Overview
2. Version picture: V0, V1, Model Runner V2
3. Repo scale
4. Top-level architecture
5. Process topology
6. Request lifecycle
7. The engine step loop
8. Scheduler and scheduling policy
9. KV cache management
10. Request state
11. Inputs and preprocessing
12. Configuration
13. Attention backend selection
14. Model execution: the model runner
15. The V1-vs-MRV2 switch
16. The worker
17. Model layers: attention, MoE, linear, RoPE, quant, pooler
18. Sampling and logits
19. Output and detokenization
20. Distributed and parallelism
21. Compilation and CUDA graphs
22. KV disaggregation
23. Model framework and the models package
24. LoRA
25. Multimodal input
26. Tokenizers
27. Guided output
28. Reasoning and tool parsing
29. Platform abstraction
30. Design principles
31. Appendix A: contract cross-reference
32. Appendix B: notes index

---

## 1. Overview

vLLM runs large language models. The V1 engine is the current default engine.
It serves many requests at once. It runs on CUDA, ROCm, and CPU. This report
explains how the engine works, module by module, then connects the modules with
their interface contracts.

The report has two parts. Part one (sections 2-30) describes each module and its
role. Part two (the `synthesis/` contracts, summarized in section 31) describes
what data crosses each module boundary. Both parts cite real classes, functions,
and line numbers from the checkout.

The reader should know that this checkout is a customized fork (DeepSeek / ROCm /
ITER flavor). It is built on the V1 engine. The generic structure matches
upstream V1. The model-specific code goes in the models and vendor directories.

## 2. Version picture: V0, V1, Model Runner V2

This is a common source of confusion. Here is the clear picture.

- **V0** was the first engine. It is removed in the current release. It exists
  only in older versions.
- **V1** is the current default engine. It ships since v0.8.0. This report is
  about V1.
- **Model Runner V2 (MRV2)** is the newest rewrite of just the *model runner*.
  The model runner is the part that runs the forward pass on the GPU. V1 made
  MRV2 the default runner. The older V1 runner becomes deprecated.

There is **no separate "vLLM V2" product**. V1 is the engine. MRV2 is one piece
of V1, the model runner. The word "V1" and "MRV2" can mean the engine or the
runner, depending on context. The notes state both uses clearly.

The runner switch is one config flag: `VllmConfig.use_v2_model_runner`
(`config/vllm.py:703`). The fork defaults MRV2 on, unless Triton is missing or a
feature is unsupported. This report explains the switch in section 15.

## 3. Repo scale

The checkout is large. The facts below are checked against the cloned repo
(`<local checkout>/vllm`).

- **5120** Python files.
- **~817K** lines of Python.
- Heaviest packages: `model_executor` (~376K), `v1` (~187K), `models` (~150K),
  `distributed` (~80K), `entrypoints` (~45K).

The `v1` package holds the engine. The `model_executor` package holds the model
layers. The models package holds the per-model code. This report covers `v1`
mostly, and `model_executor` where the runner touches layers.

## 4. Top-level architecture

The engine is a per-request loop. It runs in the background. Each step it
processes a batch of requests. It repeats until every request finishes.

```
API request  ->  input  ->  schedule  ->  KV cache  ->  model run  ->  sample  ->  output  ->  HTTP response
```

Each arrow is a contract. Each contract names the classes and line numbers that
cross the boundary. The engine has three processes. Each process owns a layer.
The processes talk over one message type.

The engine separates three concerns:

1. **The frontend.** It talks to the client. It renders input. It streams output.
2. **The engine core.** It schedules. It owns the KV cache. It runs the loop.
3. **The worker.** It holds the model. It runs on the GPU.

The split is deliberate. The loop is CPU-bound. The frontend is I/O-bound. If
they shared a process, the loop would starve the client responses.

## 5. Process topology

The system runs as separate processes. A request crosses each boundary once on
the way in, and once on the way out.

```
FRONTEND / API PROCESS
  HTTP routes (OpenAI, Anthropic, Cohere, pooling)
  Shared serving backbone: GenerateBaseServing
  Renderer (tokenize + multimodal)
  InputProcessor: PromptType -> EngineCoreRequest
  AsyncLLM: admission + per-request glue
        |  EngineCoreClient  (ZMQ ROUTER / PULL, msgpack)
        v
ENGINECORE PROCESS (one per DP wave)
  EngineCore.step(): the CPU loop
  Scheduler: queue + policy
  KVCacheManager: blocks, ref-count, prefix
        |  EngineCoreRequest <-> SchedulerOutput
        v
WORKER PROCESS (GPU)
  GPUWorker: model, device, NCCL, PP
  GPUModelRunner (MRV2): execute_model + sample_tokens
  Attention / MoE / Linear / RoPE / Pooler
  Sampler, detokenizer
```

Facts about the topology:

- The **frontend tokenizes**. It renders a raw prompt to an `EngineInput` before
  the request crosses the boundary. The engine core never tokenizes.
- The **engine core schedules**. It owns the KV cache and the loop. It never
  talks to the client.
- The **frontend does not schedule**. `AsyncLLM` is glue. It adds a request, then
  drains per-request queues.
- **Admission is in the frontend.** `AsyncLLM.check_admission` counts in-flight
  requests. The engine has no queue cap. The cap is `max_num_queued_reqs`.
- One **`EngineCoreClient` message** crosses each boundary. It carries an
  `EngineCoreRequest` (in) or `EngineCoreOutputs` (out). It uses ZMQ ROUTER for
  input, PULL for output, and msgpack to serialize.

The full details are in `synthesis/contracts-serving-engine.md`.

## 6. Request lifecycle

A request passes through these stages. Each stage is a contract boundary.

```
1.  HTTP request          API server route            serving-engine
2.  PromptType (raw)      Renderer: tokenize + MM     inputs
3.  EngineInput           InputProcessor.process_inputs(  inputs
4.  Admission check       AsyncLLM.check_admission    serving-engine
5.  EngineCoreClient.add_request  ZMQ -> engine-core     serving-engine
6.  EngineCore.step()     Scheduler.schedule()           scheduling
7.  GPUModelRunner        execute_model + sample_tokens  model-execution
8.  Sampler               logits -> token                sampling
9.  OutputProcessor       EngineCoreOutputs -> RequestOutput  sampling
10. AsyncLLM.generate     API server generator           serving-engine
11. SSE / JSON response   HTTP back to client            serving-engine
```

Stages 6 to 9 repeat every step. Each stage feeds the next. The engine core
coordinates. The frontend streams. The worker computes.

The output reassembly happens in the frontend, not the engine. The engine core
produces outputs in iteration batches. These batches do not match any single
request. So the frontend splits each batch into per-request queues. The
`OutputProcessor.process_outputs` is the only function allowed to loop over the
whole batch. (Contracts: serving-engine §4, sampling §5.)

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="The engine core sends one batch per step with outputs for requests A, B and C. OutputProcessor.process_outputs is the only loop over the batch; it splits the batch into one queue per request, and each queue streams to its own client."><title>The engine core sends one batch per step with outputs for requests A, B and C. OutputProcessor.process_outputs is the only loop over the batch; it splits the batch into one queue per request, and each queue streams to its own client.</title><desc>The engine core speaks in whole batches; the frontend splits each batch into one stream per request.</desc>
<defs><marker id="d232a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d232b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">EngineCoreOutputs: one batch per step</text>
<rect class="bx" x="20" y="32" width="440" height="48" rx="6"/>
<rect class="bxa" x="30" y="40" width="130" height="32" rx="4"/><text class="s" x="95" y="61" text-anchor="middle">req A: +1 token</text>
<rect class="bxa" x="175" y="40" width="130" height="32" rx="4"/><text class="s" x="240" y="61" text-anchor="middle">req B: +1 token</text>
<rect class="bxa" x="320" y="40" width="130" height="32" rx="4"/><text class="s" x="385" y="61" text-anchor="middle">req C: finished</text>
<path class="la" d="M240,80 V110" marker-end="url(#d232b)"/>
<rect class="bxa" x="80" y="112" width="320" height="50" rx="6"/>
<text class="mono" x="240" y="133" text-anchor="middle">OutputProcessor.process_outputs</text>
<text class="s ac" x="240" y="152" text-anchor="middle">the only loop over the whole batch</text>
<path class="ln" d="M160,162 L101,200" marker-end="url(#d232a)"/>
<path class="ln" d="M240,162 V200" marker-end="url(#d232a)"/>
<path class="ln" d="M320,162 L379,200" marker-end="url(#d232a)"/>
<rect class="bx" x="30" y="202" width="130" height="34" rx="4"/><text x="95" y="224" text-anchor="middle">queue A</text>
<rect class="bx" x="175" y="202" width="130" height="34" rx="4"/><text x="240" y="224" text-anchor="middle">queue B</text>
<rect class="bx" x="320" y="202" width="130" height="34" rx="4"/><text x="385" y="224" text-anchor="middle">queue C</text>
<path class="lo" d="M95,236 V264" marker-end="url(#d232a)"/>
<path class="lo" d="M240,236 V264" marker-end="url(#d232a)"/>
<path class="lo" d="M385,236 V264" marker-end="url(#d232a)"/>
<rect class="bxo" x="30" y="266" width="130" height="34" rx="4"/><text x="95" y="288" text-anchor="middle">client A</text>
<rect class="bxo" x="175" y="266" width="130" height="34" rx="4"/><text x="240" y="288" text-anchor="middle">client B</text>
<rect class="bxo" x="320" y="266" width="130" height="34" rx="4"/><text x="385" y="288" text-anchor="middle">client C</text>
<text class="s m" x="240" y="322" text-anchor="middle">AsyncLLM.generate per request, then SSE / JSON</text>
</svg>
<figcaption>The engine core speaks in whole batches; the frontend splits each batch into one stream per request.</figcaption>
</figure>

## 7. The engine step loop

The heart of the engine is `EngineCore.step()` in
`vllm/v1/engine/core.py`. It runs on the asyncio loop, but each call is CPU work,
not I/O. The non-batch path is:

```
EngineCore.step():
    if not self.scheduler.has_requests():
        return ({}, False)                       # nothing to do
    scheduler_output = self.scheduler.schedule() # decide the batch
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(scheduler_output)
    self._process_aborts_queue()
    self.scheduler.update_from_output(scheduler_output)
```

One call per step. Each call makes one decision (which requests, how many
tokens) and launches one model run. The model run is async. The result comes
back on the next loop. The engine never talks to clients. It talks only to the
scheduler (in) and the worker (out). (Contracts: scheduling §5.)

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="One EngineCore.step call, time going down. The CPU schedules, launches execute_model without blocking, builds the grammar bitmask while the GPU runs the forward pass, waits on the result, calls sample_tokens, then processes aborts and updates the scheduler from the output."><title>One EngineCore.step call, time going down. The CPU schedules, launches execute_model without blocking, builds the grammar bitmask while the GPU runs the forward pass, waits on the result, calls sample_tokens, then processes aborts and updates the scheduler from the output.</title><desc>Time goes down. The CPU builds the grammar bitmask while the GPU runs the forward pass, so the two overlap.</desc>
<defs><marker id="d232c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d232d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="105" y="22" text-anchor="middle">engine core (CPU)</text>
<text class="h" x="390" y="22" text-anchor="middle">worker (GPU)</text>
<rect class="bx" x="20" y="40" width="170" height="34" rx="5"/><text class="mono" x="105" y="62" text-anchor="middle">schedule()</text>
<path class="la" d="M190,62 H318" marker-end="url(#d232d)"/>
<text class="s ac" x="255" y="54" text-anchor="middle">execute_model</text>
<text class="s m" x="255" y="80" text-anchor="middle">non_block=True</text>
<rect class="bxa" x="320" y="48" width="140" height="122" rx="5"/>
<text x="390" y="104" text-anchor="middle">forward</text><text x="390" y="122" text-anchor="middle">pass</text>
<path class="ln" d="M105,74 V90" marker-end="url(#d232c)"/>
<rect class="bx" x="20" y="92" width="170" height="34" rx="5"/><text x="105" y="114" text-anchor="middle">grammar bitmask</text>
<text class="s ok" x="255" y="113" text-anchor="middle">overlap</text>
<path class="lo" d="M196,109 H226 M284,109 H314"/>
<path class="ln" d="M105,126 V142" marker-end="url(#d232c)"/>
<rect class="bx dash" x="20" y="144" width="170" height="34" rx="5"/><text class="mono" x="105" y="166" text-anchor="middle">future.result()</text>
<path class="ln dash" d="M318,160 H192" marker-end="url(#d232c)"/>
<text class="s m" x="255" y="152" text-anchor="middle">returns None</text>
<path class="la" d="M105,178 V218 H318" marker-end="url(#d232d)"/>
<text class="s ac" x="255" y="210" text-anchor="middle">sample_tokens</text>
<rect class="bxa" x="320" y="196" width="140" height="44" rx="5"/><text x="390" y="223" text-anchor="middle">sample</text>
<path class="lo" d="M390,240 V323 H192" marker-end="url(#d232c)"/>
<text class="s ok" x="255" y="315" text-anchor="middle">sampled tokens</text>
<path class="ln" d="M105,218 V252" marker-end="url(#d232c)"/>
<rect class="bx" x="20" y="254" width="170" height="34" rx="5"/><text x="105" y="276" text-anchor="middle">process aborts</text>
<path class="ln" d="M105,288 V304" marker-end="url(#d232c)"/>
<rect class="bxo" x="20" y="306" width="170" height="34" rx="5"/><text class="mono" x="105" y="328" text-anchor="middle">update_from_output</text>
<text class="s m" x="240" y="362" text-anchor="middle">one call = one batch decision + one model run</text>
</svg>
<figcaption>Time goes down. The CPU builds the grammar bitmask while the GPU runs the forward pass, so the two overlap.</figcaption>
</figure>

## 8. Scheduler and scheduling policy

The scheduler decides the batch. It decides which requests to run and how many
tokens each computes this step. It never touches model tensors. It owns only
policy and queueing.

The scheduler reads its inputs, then writes a plan. The plan is a
`SchedulerOutput`. It says, for each request, how many tokens to compute. The
contract is `SchedulerInterface.schedule()`
(`vllm/v1/core/sched/interface.py:38`).

The scheduler has two internal queues. The `running` list holds active requests.
The `waiting` list holds new or blocked requests. It scans both. The first pass
is the running pass. The second pass is the waiting pass.

**Token budget.** Two budgets gate each step:

- `token_budget = max_num_scheduled_tokens`. This caps tokens in prefill.
- `input_budget = max_num_batched_tokens`. This caps the total row count.

Per request, the scheduler computes the token need:

```
num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens
```

The formula is at `vllm/v1/core/sched/scheduler.py:703`. It subtracts what the
request already computed. The remainder is what it needs this step.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Two token rows with the num_computed_tokens cursor. In prefill the cursor sits inside the prompt after a prefix-cache hit; the rest of the prompt is num_new_tokens, and chunked prefill runs only part of it this step. In decode the cursor sits before the newest output token; num_new_tokens is that token plus the draft tokens."><title>Two token rows with the num_computed_tokens cursor. In prefill the cursor sits inside the prompt after a prefix-cache hit; the rest of the prompt is num_new_tokens, and chunked prefill runs only part of it this step. In decode the cursor sits before the newest output token; num_new_tokens is that token plus the draft tokens.</title><desc>One cursor, num_computed_tokens, decides both the work for this step and whether the request is in prefill or decode.</desc>
<text class="h" x="20" y="22">prefill: computed &lt; prompt length</text>
<text class="s ok" x="76" y="44" text-anchor="middle">prefix hit</text>
<text class="s ac" x="202" y="44" text-anchor="middle">this step</text>
<text class="s m" x="314" y="44" text-anchor="middle">next step</text>
<rect class="bxo" x="20" y="50" width="28" height="28"/><text class="s mono" x="34" y="69" text-anchor="middle">p</text>
<rect class="bxo" x="48" y="50" width="28" height="28"/><text class="s mono" x="62" y="69" text-anchor="middle">p</text>
<rect class="bxo" x="76" y="50" width="28" height="28"/><text class="s mono" x="90" y="69" text-anchor="middle">p</text>
<rect class="bxo" x="104" y="50" width="28" height="28"/><text class="s mono" x="118" y="69" text-anchor="middle">p</text>
<rect class="bxa" x="132" y="50" width="28" height="28"/><text class="s mono" x="146" y="69" text-anchor="middle">p</text>
<rect class="bxa" x="160" y="50" width="28" height="28"/><text class="s mono" x="174" y="69" text-anchor="middle">p</text>
<rect class="bxa" x="188" y="50" width="28" height="28"/><text class="s mono" x="202" y="69" text-anchor="middle">p</text>
<rect class="bxa" x="216" y="50" width="28" height="28"/><text class="s mono" x="230" y="69" text-anchor="middle">p</text>
<rect class="bxa" x="244" y="50" width="28" height="28"/><text class="s mono" x="258" y="69" text-anchor="middle">p</text>
<rect class="bx dash" x="272" y="50" width="28" height="28"/><text class="s mono" x="286" y="69" text-anchor="middle">p</text>
<rect class="bx dash" x="300" y="50" width="28" height="28"/><text class="s mono" x="314" y="69" text-anchor="middle">p</text>
<rect class="bx dash" x="328" y="50" width="28" height="28"/><text class="s mono" x="342" y="69" text-anchor="middle">p</text>
<path class="la" d="M132,46 V84"/>
<text class="s ac" x="132" y="100" text-anchor="middle">num_computed_tokens</text>
<path class="ln" d="M132,108 v6 H356 v-6"/>
<text class="s" x="244" y="130" text-anchor="middle">num_new_tokens (rest of prompt)</text>
<text class="s m" x="244" y="148" text-anchor="middle">budget cap cuts it into chunks</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="h" x="20" y="184">decode: computed ≥ prompt length</text>
<text class="s m" x="104" y="206" text-anchor="middle">prompt</text>
<text class="s m" x="230" y="206" text-anchor="middle">output</text>
<text class="s m" x="300" y="206" text-anchor="middle">draft</text>
<rect class="bxo" x="20" y="212" width="28" height="28"/><text class="s mono" x="34" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="48" y="212" width="28" height="28"/><text class="s mono" x="62" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="76" y="212" width="28" height="28"/><text class="s mono" x="90" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="104" y="212" width="28" height="28"/><text class="s mono" x="118" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="132" y="212" width="28" height="28"/><text class="s mono" x="146" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="160" y="212" width="28" height="28"/><text class="s mono" x="174" y="231" text-anchor="middle">p</text>
<rect class="bxo" x="188" y="212" width="28" height="28"/><text class="s mono" x="202" y="231" text-anchor="middle">o</text>
<rect class="bxo" x="216" y="212" width="28" height="28"/><text class="s mono" x="230" y="231" text-anchor="middle">o</text>
<rect class="bxa" x="244" y="212" width="28" height="28"/><text class="s mono" x="258" y="231" text-anchor="middle">o</text>
<rect class="bxa dash" x="272" y="212" width="28" height="28"/><text class="s mono" x="286" y="231" text-anchor="middle">d</text>
<rect class="bxa dash" x="300" y="212" width="28" height="28"/><text class="s mono" x="314" y="231" text-anchor="middle">d</text>
<path class="la" d="M244,208 V246"/>
<text class="s ac" x="238" y="262" text-anchor="end">num_computed_tokens</text>
<path class="ln" d="M244,246 v6 H328 v-6"/>
<text class="s" x="250" y="270">new = 1 + drafts</text>
<text class="s mono" x="20" y="292">num_new_tokens = num_tokens_with_spec</text>
<text class="s mono" x="44" y="308">+ num_output_placeholders − num_computed_tokens</text>
</svg>
<figcaption>One cursor, num_computed_tokens, decides both the work for this step and whether the request is in prefill or decode.</figcaption>
</figure>

**Which requests first.** The scheduler scans `continue`, not `break`. So one big
request cannot starve the queue. It relaxes pure first-in-first-out to keep the
queue moving. The queue order type is either `FCFSRequestQueue` (FIFO) or
`PriorityRequestQueue` (heap by priority, arrival, id). The factory is
`create_request_queue` (`request_queue.py:200`).

**Chunked prefill.** When enabled, the scheduler caps the tokens. A long prompt
may stay in `_inflight_prefills` and continue next step. This keeps each step
bounded.

**Prefix cache.** The scheduler looks up the local prefix cache. It finds blocks
the request already shares with earlier requests. With a KV connector, it may
also find a longer external hit. Prefix caching is the biggest reuse in the
system. It avoids recomputing blocks the model already saw.

**Preemption.** If the scheduler cannot fit a request, it preempts the
lowest-priority running request. It frees that request's blocks and tries again.
Preemption is the backstop. It prefers to keep new requests moving. (Contracts:
scheduling §1, §3.)

## 9. KV cache management

The KV cache stores key and value tensors. It stores them in fixed-size blocks.
Blocks hold a slice of the sequence. The cache grows, then evicts.

The scheduler never touches the pool directly. It asks the `KVCacheManager`
(`vllm/v1/core/kv_cache_manager.py:131`). The manager is the scheduler-facing
facade. The pool is the `BlockPool` (`vllm/v1/core/block_pool.py:136`).

**Allocation.** `allocate_slots(request)` builds the block layout. It then
commits the cache. It commits only the verified tokens. A speculative-decode
draft token is not yet accepted. So the manager holds it back. The call is
`kv_cache_manager.py:371`.

**Ref-counting.** Each block has a reference count. A block is free when its
count is zero. Blocks never move once allocated. So the block table is stable.
So the count is a true owner count. Eviction is lazy. It happens at allocation
time, not at free time.

**Prefix hashing.** A block has a hash. The hash chains over parent hash plus
token IDs plus multimodal and LoRA keys. So identical prefixes hash to the same
value. The scheduler then finds the shared blocks and shares them. This is the
whole mechanism for prefix caching. The hasher is `hash_block_tokens`
(`kv_cache_utils.py:656`).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Requests A and B share a prefix. Each block hash chains over the parent hash and the block's token ids, so both get hashes h0 and h1 for the first two blocks and point to the same physical blocks b0 and b1, which have ref count 2. Block b3 has ref count 0 but keeps its hash; it is evicted only when it is handed out again."><title>Requests A and B share a prefix. Each block hash chains over the parent hash and the block's token ids, so both get hashes h0 and h1 for the first two blocks and point to the same physical blocks b0 and b1, which have ref count 2. Block b3 has ref count 0 but keeps its hash; it is evicted only when it is handed out again.</title><desc>Equal prefixes give equal hashes, so two requests point at the same blocks; a freed block keeps its hash until it is reused.</desc>
<defs><marker id="d232e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d232f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">block hash chain</text>
<text x="20" y="62">req A</text>
<rect class="bxo" x="80" y="40" width="100" height="34" rx="4"/><text class="mono" x="130" y="62" text-anchor="middle">h0</text>
<rect class="bxo" x="210" y="40" width="100" height="34" rx="4"/><text class="mono" x="260" y="62" text-anchor="middle">h1</text>
<rect class="bx" x="340" y="40" width="100" height="34" rx="4"/><text class="mono" x="390" y="62" text-anchor="middle">h2</text>
<path class="lo" d="M180,57 H208" marker-end="url(#d232f)"/><path class="ln" d="M310,57 H338" marker-end="url(#d232e)"/>
<text x="20" y="108">req B</text>
<rect class="bxo" x="80" y="86" width="100" height="34" rx="4"/><text class="mono" x="130" y="108" text-anchor="middle">h0</text>
<rect class="bxo" x="210" y="86" width="100" height="34" rx="4"/><text class="mono" x="260" y="108" text-anchor="middle">h1</text>
<rect class="bx" x="340" y="86" width="100" height="34" rx="4"/><text class="mono" x="390" y="108" text-anchor="middle">h3</text>
<path class="lo" d="M180,103 H208" marker-end="url(#d232f)"/><path class="ln" d="M310,103 H338" marker-end="url(#d232e)"/>
<text class="s m" x="20" y="142">hᵢ = hash(parent hash, token ids, MM / LoRA keys)</text>
<text class="s mono" x="20" y="168">A block table: b0 b1 b2</text>
<text class="s mono" x="20" y="186">B block table: b0 b1 b4</text>
<text class="s ok" x="250" y="177">same prefix, same blocks</text>
<text class="h" x="20" y="216">BlockPool</text>
<rect class="bxo" x="30" y="224" width="70" height="46"/><text class="mono" x="65" y="243" text-anchor="middle">b0</text><text class="s" x="65" y="262" text-anchor="middle">ref 2</text>
<rect class="bxo" x="100" y="224" width="70" height="46"/><text class="mono" x="135" y="243" text-anchor="middle">b1</text><text class="s" x="135" y="262" text-anchor="middle">ref 2</text>
<rect class="bx" x="170" y="224" width="70" height="46"/><text class="mono" x="205" y="243" text-anchor="middle">b2</text><text class="s" x="205" y="262" text-anchor="middle">ref 1</text>
<rect class="bxw" x="240" y="224" width="70" height="46"/><text class="mono" x="275" y="243" text-anchor="middle">b3</text><text class="s" x="275" y="262" text-anchor="middle">ref 0</text>
<rect class="bx" x="310" y="224" width="70" height="46"/><text class="mono" x="345" y="243" text-anchor="middle">b4</text><text class="s" x="345" y="262" text-anchor="middle">ref 1</text>
<rect class="bx dash" x="380" y="224" width="70" height="46"/><text class="mono" x="415" y="243" text-anchor="middle">b5</text><text class="s" x="415" y="262" text-anchor="middle">ref 0</text>
<text class="s wa" x="275" y="288" text-anchor="middle">free, hash kept</text>
<text class="s m" x="415" y="288" text-anchor="middle">free, empty</text>
<text class="s wa" x="240" y="316" text-anchor="middle">evicted lazily: only when b3 is handed out again</text>
</svg>
<figcaption>Equal prefixes give equal hashes, so two requests point at the same blocks; a freed block keeps its hash until it is reused.</figcaption>
</figure>

**Groups.** A model can have several KV cache groups. Each group can have a
different block size. So the manager is group-aware. A coordinator fans the
group-agnostic ops out to per-type managers. The hybrid coordinator runs a
fixed-point loop so all groups agree on a hit. (Contracts: scheduling §3.)

## 10. Request state

A request has two mirror images. One lives on the CPU. One lives on the GPU.

- **CPU side: `Request`** (`vllm/v1/request.py:60`). It is the mutable record of
  the whole lifecycle. It holds token counts, the status, block hashes, and KV
  hints.
- **GPU side: `RequestState`** (`vllm/v1/worker/gpu/states.py:10`). It is the
  dense tensor mirror. It holds fixed-length arrays indexed by a compact slot.

The CPU status decides scheduling. The GPU rows decide execution. The same
request appears in both, connected by request id, block ids, and
`num_computed_tokens`.

**The status.** `RequestStatus` is an integer enum. The states are
WAITING, RUNNING, PREEMPTED, then the finished set. The finish test is a single
integer compare: `is_finished = status > PREEMPTED`. This works only because the
enum is ordered pending, running, preempted, finished. The finish reason maps the
status to a `FinishReason` (STOP, LENGTH, ABORT, ERROR, REPETITION). (Contracts:
scheduling §4, sampling §7.)

**The per-step handoff.** The scheduler admits a request and sets it RUNNING. The
worker calls `req_states.add_request(...)` to give it a slot. The worker then
`finish_requests(...)` when the scheduler reports the request finished. The
CPU-GPU loop closes each step. (Contracts: scheduling §4.)

**A correction.** The old V0 objects `Sequence` and `SequenceStatus` do not
exist in this checkout. The `vllm/sequence/` package is deleted. The live
equivalent is the V1 `Request` and `RequestStatus`. Only
`IntermediateTensors` survives in `vllm/sequence.py`. It carries hidden states
across pipeline stages.

## 11. Inputs and preprocessing

The input path turns a raw prompt into an immutable request. It is a four-stage
chain.

```
PromptType  ->  Renderer  ->  EngineInput  ->  InputProcessor.process_inputs()  ->  EngineCoreRequest
```

**Stage 1: PromptType.** This is the raw input the API accepts. It is a union. It
has three shapes: a text prompt (`{"prompt": str}`), a token prompt (a list of
token ids), and an embeds prompt (a tensor). It is declared in
`vllm/inputs/llm.py:226`.

**Stage 2: Renderer.** The renderer tokenizes the prompt. It also preprocesses
multimodal media. This is the blocking work. So the frontend runs it off the
event loop, on a shared thread pool. The call is
`Renderer.render_cmpl()`. The output is an `EngineInput`
(`vllm/inputs/engine.py:266`).

**Stage 3: InputProcessor.** `process_inputs` (`input_processor.py:373`) is pure
synchronous logic. It does not tokenize. It receives an already-rendered
`EngineInput`. It validates parameters. It clones the `SamplingParams` so it
never mutates the caller's object. It resolves the data-parallel rank. It
flattens multimodal items and sorts them by line position. It returns one
`EngineCoreRequest`.

**Stage 4: EngineCoreRequest.** This is an immutable IPC struct. It is a
msgspec struct. It has compact positional serialization. It crosses the
API-server to engine-core boundary. Its fields are request id, prompt token ids,
prompt embeds, multimodal features, params, and LoRA. The factory
`assign_request_id` rewrites the client id so abort can route back.

**The unified input.** The task title said `V1Inputs`. No class has that name.
The unified input is the `EngineInput` plus the request state the processor
stamps on. It carries three concerns: token ids (or embeds), positions (the line
cursor), and multimodal media.

**Prefill vs decode is a compare, not a flag.** The test is
`num_computed_tokens < num_prompt_tokens`. The cursor
`num_computed_tokens` is the prefix-cache heartbeat. It starts at 0. The
scheduler advances it. (Contracts: inputs §1, §2.)

## 12. Configuration

The engine has one root config object: `VllmConfig`
(`vllm/config/vllm.py:340`). It holds every `*_Config` together. One object
passes everywhere. The build path is:

```
CLI flags / VLLM_* envs  ->  EngineArgs
  -> EngineArgs.create_engine_config  ->  VllmConfig(...)  ->  set_current_vllm_config()
```

The config has two jobs.

1. **Hold the graph shape.** Every input that changes the computation graph
   lives in the config. `compute_hash()` walks every nested config. It collects
   each child's hash. It returns a 10-char SHA-256. This hash is the key that
   decides when a compiled graph can be reused.
2. **Validate and resolve.** `__post_init__` runs a cross-field cascade. It
   resolves the quant config. It sets the async-scheduling mode. It disables
   compile or CUDA graphs on `enforce_eager`. It sets compile and graph ranges.

The tree has ~35 config classes across ~30 modules. Each class owns one concern:
model, cache, scheduler, parallel, speculative, compilation, quant, attention,
and more.

**The model config is the authoritative child.** It holds the tokenizer, dtype,
architecture, heads, and layers. It also carries `use_mla` and `is_moe`. Those
two flags drive a lot of the downstream selection. (Contracts: inputs §4.)

## 13. Attention backend selection

The runner never computes attention itself. Each attention layer asks one
selector for its backend. The selector returns one concrete backend subclass.

The selector is `get_attn_backend` (`vllm/v1/attention/selector.py:105`). It
builds an `AttentionSelectorConfig`. That config carries every signal: head size,
dtype, MLA, sparse, PCP, DCP, and more. It then asks the current platform for the
highest-priority backend that still validates. The platform resolver is
`current_platform.get_attn_backend_cls` (`cuda.py:420`).

The selected backend is an `AttentionBackend` abstract class. It declares:

- `get_impl_cls()` returns the impl class. The impl owns weights and runs the
  forward.
- `get_builder_cls()` returns the metadata builder. The builder turns batch
  bookkeeping into CUDA-graph-safe metadata.
- Capability predicates: supports-head-size, supports-MLA, supports-PCP,
  supports-DCP, and more.
- `validate_configuration()` returns reason strings. Empty means valid.
- `forward_includes_kv_cache_update` is the key flag. It defaults to true.
  FlashAttention sets it false. FA2 fuses the cache update. So the engine adds a
  separate `concat_and_cache_*` op.

The layer then instantiates the impl. The impl calls the ops. The ops are
Triton kernels. The prefill kernel, the decode kernel, the MLA kernel, and the
segmented-reduce kernel all live in `vllm/v1/attention/ops/`. (Contracts:
model-execution §3.)

**The attention metadata.** The runner consumes base `AttentionMetadata`
(`vllm/v1/attention/backend.py:379`). The concrete metadata lives in per-backend
subclasses. The runner reads common batch tensors on
`CommonAttentionMetadata`: `query_start_loc` (the cu_seqlens), `max_query_len` and
`max_seq_len`, the KV groups, and the decode/prefill split. There is no class
named `V1AttentionMetadata`. (Contracts: inputs §3.)

## 14. Model execution: the model runner

The model runner is the central forward path. In this checkout the runner file is
`vllm/v1/worker/gpu/model_runner.py`. Its class is `GPUModelRunner`. The worker
imports it under the alias `GPUModelRunnerV2`. This file **is** Model Runner V2.

**Entry points the worker calls.**

- `execute_model` (line ~1720) is the central forward path. It takes a
  `SchedulerOutput`. It produces an `ExecuteModelState` and, on the last pipeline
  stage, logits.
- `sample_tokens` (line ~2091) is the second half of the step. It samples a token,
  updates logprobs, builds the async output, and — under spec decode — drafts the
  next tokens.
- `pool` (line ~2290) is the embedding-model counterpart.
- `profile_run`, `capture_model`, `initialize_kv_cache`, `load_model` are setup
  methods.

**The `execute_model` flow.** It has a clear shape.

1. Do the request bookkeeping. Free finished requests. Add new ones.
2. Fast path if the step is empty.
3. Resolve the batch descriptor and DP sync. It picks the graph mode.
4. Prepare the inputs. It builds the positions, block tables, and RoPE.
5. Build the attention metadata.
6. Compute the input embeds (first pipeline stage only).
7. Dispatch the model.
8. Hand off the state to the sample call.

**The three dispatch modes.**

```
FULL       -> run_fullgraph       (one fixed padded batch)
PIECEWISE  -> run_pw_graph        (several fixed sub-shapes, no padding)
NONE       -> self.model(...)     (pure eager)
```

The mode resolves once, in `initialize_kv_cache`. (Contracts: model-execution §1.)

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Three dispatch modes over the same stack of other ops and attention. FULL runs the whole forward as one graph on a padded batch. PIECEWISE runs the ops between attention calls as graph pieces and runs attention eagerly. NONE runs everything eagerly."><title>Three dispatch modes over the same stack of other ops and attention. FULL runs the whole forward as one graph on a padded batch. PIECEWISE runs the ops between attention calls as graph pieces and runs attention eagerly. NONE runs everything eagerly.</title><desc>Highlighted boxes replay a captured CUDA graph; plain boxes run eagerly, op by op.</desc>
<text class="h" x="90" y="22" text-anchor="middle">FULL</text>
<text class="h" x="240" y="22" text-anchor="middle">PIECEWISE</text>
<text class="h" x="390" y="22" text-anchor="middle">NONE</text>
<text class="s m mono" x="90" y="40" text-anchor="middle">run_fullgraph</text>
<text class="s m mono" x="240" y="40" text-anchor="middle">run_pw_graph</text>
<text class="s m mono" x="390" y="40" text-anchor="middle">self.model()</text>
<rect class="la dash" x="27" y="54" width="126" height="204" rx="6"/>
<rect class="bxa" x="35" y="60" width="110" height="32" rx="4"/><text x="90" y="81" text-anchor="middle">other ops</text>
<rect class="bxa" x="35" y="100" width="110" height="32" rx="4"/><text x="90" y="121" text-anchor="middle">attention</text>
<rect class="bxa" x="35" y="140" width="110" height="32" rx="4"/><text x="90" y="161" text-anchor="middle">other ops</text>
<rect class="bxa" x="35" y="180" width="110" height="32" rx="4"/><text x="90" y="201" text-anchor="middle">attention</text>
<rect class="bxa" x="35" y="220" width="110" height="32" rx="4"/><text x="90" y="241" text-anchor="middle">other ops</text>
<rect class="bxa" x="185" y="60" width="110" height="32" rx="4"/><text x="240" y="81" text-anchor="middle">other ops</text>
<rect class="bx" x="185" y="100" width="110" height="32" rx="4"/><text x="240" y="121" text-anchor="middle">attention</text>
<rect class="bxa" x="185" y="140" width="110" height="32" rx="4"/><text x="240" y="161" text-anchor="middle">other ops</text>
<rect class="bx" x="185" y="180" width="110" height="32" rx="4"/><text x="240" y="201" text-anchor="middle">attention</text>
<rect class="bxa" x="185" y="220" width="110" height="32" rx="4"/><text x="240" y="241" text-anchor="middle">other ops</text>
<rect class="bx" x="335" y="60" width="110" height="32" rx="4"/><text x="390" y="81" text-anchor="middle">other ops</text>
<rect class="bx" x="335" y="100" width="110" height="32" rx="4"/><text x="390" y="121" text-anchor="middle">attention</text>
<rect class="bx" x="335" y="140" width="110" height="32" rx="4"/><text x="390" y="161" text-anchor="middle">other ops</text>
<rect class="bx" x="335" y="180" width="110" height="32" rx="4"/><text x="390" y="201" text-anchor="middle">attention</text>
<rect class="bx" x="335" y="220" width="110" height="32" rx="4"/><text x="390" y="241" text-anchor="middle">other ops</text>
<text class="s ac" x="90" y="278" text-anchor="middle">one graph</text>
<text class="s m" x="90" y="296" text-anchor="middle">padded batch</text>
<text class="s ac" x="240" y="278" text-anchor="middle">graph pieces</text>
<text class="s m" x="240" y="296" text-anchor="middle">attention eager</text>
<text class="s m" x="390" y="278" text-anchor="middle">all eager</text>
</svg>
<figcaption>Highlighted boxes replay a captured CUDA graph; plain boxes run eagerly, op by op.</figcaption>
</figure>

## 15. The V1-vs-MRV2 switch

The switch is one flag: `VllmConfig.use_v2_model_runner`
(`config/vllm.py:703`). The worker reads it once (`gpu_worker.py:237`) and
picks the class in `_make_model_runner` (`gpu_worker.py:551`).

```
gpu/model_runner.py       ==  GPUModelRunner  (alias GPUModelRunnerV2)   -- MRV2
gpu_model_runner.py       ==  GPUModelRunner                                 -- MRV1
```

Selection:

- HiSparse or watermarking -> **forced V2**.
- Else env `VLLM_USE_V2_MODEL_RUNNER` wins if set.
- Else: no Triton -> V1; unsupported features -> V1; otherwise V2 (default).

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Decision tree for the runner switch. HiSparse or watermarking forces V2. Else the VLLM_USE_V2_MODEL_RUNNER env decides if set. Else missing Triton gives V1, an unsupported feature gives V1, and otherwise V2 is the default."><title>Decision tree for the runner switch. HiSparse or watermarking forces V2. Else the VLLM_USE_V2_MODEL_RUNNER env decides if set. Else missing Triton gives V1, an unsupported feature gives V1, and otherwise V2 is the default.</title><desc>The worker asks these questions in order; the first yes picks the runner class.</desc>
<defs><marker id="d232g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d232h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="280" height="38" rx="6"/><text class="mono" x="160" y="44" text-anchor="middle">HiSparse or watermarking?</text>
<rect class="bx" x="20" y="84" width="280" height="38" rx="6"/><text class="mono" x="160" y="108" text-anchor="middle">VLLM_USE_V2_MODEL_RUNNER set?</text>
<rect class="bx" x="20" y="148" width="280" height="38" rx="6"/><text class="mono" x="160" y="172" text-anchor="middle">Triton missing?</text>
<rect class="bx" x="20" y="212" width="280" height="38" rx="6"/><text class="mono" x="160" y="236" text-anchor="middle">unsupported feature?</text>
<path class="ln" d="M160,58 V82" marker-end="url(#d232g)"/><text class="s m" x="168" y="75">no</text>
<path class="ln" d="M160,122 V146" marker-end="url(#d232g)"/><text class="s m" x="168" y="139">no</text>
<path class="ln" d="M160,186 V210" marker-end="url(#d232g)"/><text class="s m" x="168" y="203">no</text>
<path class="lo" d="M160,250 V274" marker-end="url(#d232h)"/><text class="s m" x="168" y="267">no</text>
<path class="ln" d="M300,39 H338" marker-end="url(#d232g)"/><text class="s m" x="319" y="33" text-anchor="middle">yes</text>
<path class="ln" d="M300,103 H338" marker-end="url(#d232g)"/><text class="s m" x="319" y="97" text-anchor="middle">yes</text>
<path class="ln" d="M300,167 H338" marker-end="url(#d232g)"/><text class="s m" x="319" y="161" text-anchor="middle">yes</text>
<path class="ln" d="M300,231 H338" marker-end="url(#d232g)"/><text class="s m" x="319" y="225" text-anchor="middle">yes</text>
<rect class="bxa" x="340" y="20" width="120" height="38" rx="6"/><text x="400" y="44" text-anchor="middle">V2 (forced)</text>
<rect class="bx" x="340" y="84" width="120" height="38" rx="6"/><text x="400" y="108" text-anchor="middle">env decides</text>
<rect class="bxw" x="340" y="148" width="120" height="38" rx="6"/><text x="400" y="172" text-anchor="middle">V1 runner</text>
<rect class="bxw" x="340" y="212" width="120" height="38" rx="6"/><text x="400" y="236" text-anchor="middle">V1 runner</text>
<rect class="bxo" x="90" y="276" width="140" height="38" rx="6"/><text x="160" y="300" text-anchor="middle">V2 (default)</text>
<text class="s m mono" x="20" y="338">V2: gpu/model_runner.py</text><text class="s m mono" x="260" y="338">V1: gpu_model_runner.py</text>
</svg>
<figcaption>The worker asks these questions in order; the first yes picks the runner class.</figcaption>
</figure>

The payload differs:

- V2 carries `prefill_token_ids` and caches request data. So the scheduler sends
  lighter diffs.
- V1 sends full token lists. It tracks `prev_step_scheduled_req_ids` instead.

The core scheduling decision is identical. Only the payload shape changes. Both
runners go through the same worker and the same contract. (Contracts:
model-execution §2, inputs §5.)

**Fork note.** This fork is DeepSeek- and ROCm-focused. The default attention and
MoE backends in the fork diverge from vanilla upstream. Cite the note for a
specific model, not memory.

## 16. The worker

The worker is the thin orchestrating layer. Its class is `GPUWorker`
(`vllm/v1/worker/gpu_worker.py:192`). It owns the model, the device, the
weights, the memory, and the pipeline-parallel communication. It never touches
tensors or attention internals.

**Lifecycle and hot path.**

- `init_device` moves to the physical GPU. It inits NCCL before the memory
  snapshot. It builds the runner.
- `_make_model_runner` applies the V1-vs-MRV2 switch.
- `load_model` loads weights and the E2E weight-transfer engine.
- `determine_available_memory` runs a dummy forward. It measures the peak. It
  sets the KV-cache byte budget.
- `compile_or_warm_up_model` warms up kernels, captures graphs, and freezes GC.
- `execute_model` (line ~1297) is the hot path. The engine calls it every step.

**Two return shapes are deliberate.** A normal GPU replica returns
`ModelRunnerOutput`. The last pipeline stage has no downstream consumer. So the
worker returns `IntermediateTensors` there and returns `None`.

**Pipeline parallel lives in the worker, not the runner.** The runner sees only
its own layers. The worker injects received intermediate tensors. It issues a
non-blocking send for new ones. It waits on the handles at the top of the next
step. So the forward can start immediately. The runner only sees its own layers.
(Contracts: model-execution §7.)

**CPU and XPU variants.** `CPUWorker` and `XPUWorker` are thin
device-specific overrides on the GPU worker. The GPU worker is the reference base
for every backend, not just GPUs. A `WorkerSentinel` adds CUDA fault-tolerance
state so the engine can re-init a worker in place.

## 17. Model layers: attention, MoE, linear, RoPE, quant, pooler

The runner drives the model layers. Each layer has a contract.

**Attention.** Each layer resolves its backend at construction. It calls the impl
`forward`. The impl calls the ops. The ops are Triton kernels. The dense path is
FlashAttention. The MLA path uses a long-context attention impl. The segmented
path splits the key across ranks. The KV store kernel writes to paged cache.

**MoE.** MoE splits the FFN into experts. The fork renames `GatedTopkE` to
`RoutedExperts`. The fused forward path is `fused_experts_impl`
(`vllm/model_executor/layers/fused_moe/fused_moe.py:1652`). It does: select
experts, align to block size, run two GEMMs, then sum with the top-k weights. The
merge folds the expert results into the output. MoE runs on the quant method
applies to each expert. (Contracts: model-execution §4.)

**Quantization.** Quant turns a checkpoint's quant-method string into runnable,
quantized layers. One class pair per technique: a config and a method. The
resolution chain is `get_quantization_config` -> `resolve_quant_method` ->
`config.get_quant_method(layer)`. It dispatches on layer kind. The main engines
are GPTQ/Marlin, FP8, AWQ, and online int8 for MoE. (Contracts: model-execution §5.)

**Linear.** Two decoupled abstractions. `LinearMethodBase` is what to multiply
(the quant concern). `LinearBase` is how to shard (the TP concern). The layer
owns sharding. The method owns math. The seam is `layer.quant_method.apply`. A
new subclass, `DCPGroupColumnParallelLinear`, shards output across DCP groups so
MLA decode skips the query all-gather. This subclass exists for the V2 decode
path.

**RoPE.** Rotary embeddings build the cache once and apply it every token. Each
subclass overrides only the cache recipe. The runner calls `rotary_emb(positions,
q, k)`. (Contracts: model-execution §6.)

**Pooler.** The embedding-model runner is `PoolingRunner`
(`vllm/v1/worker/gpu/pool/pooling_runner.py:139`). It trims the hidden states,
builds pooling metadata, calls the model pooler, then post-processes. It has no
V1 variant. It is hard-coded to the V2 contract.

## 18. Sampling and logits

The runner turns logits into tokens. Then the engine turns tokens into text.

**`SamplingParams`** is one msgspec struct per request. It carries the knobs:
`n`, penalties, temperature, top-p, top-k, min-p, seed, stop strings,
logprobs, structured outputs. Greedy is defined as `temperature < _SAMPLING_EPS`.
Only changed fields cross the boundary, because `omit_defaults=True`.

**The sampler pipeline** is one Triton kernel per transform, in fixed order:

```
bias -> penalties -> bad words -> thinking budget -> temperature -> min_p -> top_k/top_p
```

Thinking budget runs last, so nothing scales it away. The random draw is a
Gumbel-sample kernel with a seeded Murmur3 hash. Draft and target draws use
different salts. (Contracts: sampling §1, §2.)

**Guided output applies a bitmask before the processors.** The frontend parser
turns the structured-output request into an xgrammar format. The backend manager
returns a per-token bitmask. The runner applies it to the logits. Grammar is
per-request. The backend is per-server. (Contracts: sampling §3, crosscutting §6.)

**Logprobs.** `FlatLogprobs` flattens all positions into primitive lists. It cuts
garbage collection at scale. The GPU kernels compute log-probs only at gathered
token ids. They never materialize the full batch-vocab tensor.

**A correction.** The task name `Sequence` and `SequenceState` do not exist here.
The live object is `Request`. (Contracts: sampling §4.)

## 19. Output and detokenization

The detokenizer turns token ids into text. It does it one step at a time. It
checks stop strings. It yields streaming deltas.

**The classes.** `IncrementalDetokenizer` is the base.
`FastIncrementalDetokenizer` uses a HuggingFace decode stream.
`SlowIncrementalDetokenizer` is pure Python and keeps read offsets to defeat the
space-add heuristic. Both paths are per-request.

**Stop strings.** `check_stop_strings` finds the stop string that completes
earliest. Spec decode needs this correctness. It returns the stop string and how
much to truncate.

**The output objects.** `CompletionOutput` is one sequence. `RequestOutput` is the
request container. It has the text, the token ids, the logprobs, the finish
reason, and the metrics. The output processor builds them. A `**kwargs` field
keeps the model forward-compatible. (Contracts: sampling §5, §6.)

## 20. Distributed and parallelism

The model spans processes. Each dimension is a group.

**Process groups.** `distributed/parallel_state.py` "takes over the control of the
distributed environment from PyTorch." It builds a 5-D lattice:
`ExternalDP × DP × PP × PCP × TP`. The accessor methods are the address book.
Every collective has an out-of-place, group-name-keyed free function. This lets
`torch.compile` capture it.

**Transport.** `distributed/device_communicators/` is the engine behind the address
book. `CudaCommunicator.all_reduce` picks the fastest backend that respects
batch-invariant ordering. Only the TP group gets the fast custom kernels. The
backends include NCCL, QuickReduce, DeepEP, FlashInfer, and a bare torch fallback.

**Pipeline parallel.** Non-last stages return `IntermediateTensors`. The last
stage produces logits. A sibling `pp_broadcast` group returns sampled tokens. PP
and TP never share group objects.

**Expert parallel and EPLB.** MoE expert weights shard across EP ranks. Every
forward does an all-to-all to dispatch, then to combine. EPLB reshuffles which
expert lives on which GPU so each rank tracks the token mix. It moves weights one
layer per step, in a background thread, so it never blocks forward.

**KV disaggregation.** A KV connector splits one connector class into a
scheduler-side instance (routing by token count) and a worker-side instance
(moving bytes). The data move happens inside the attention forward. (Contracts:
distributed-compile §1-5, scheduling §6.)

## 21. Compilation and CUDA graphs

Two subsystems make the model run fast on GPU. Both are driven by config.

**Compilation.** `vllm/compilation/` is a bespoke `torch.compile` backend. It
splits the graph piecewise. It layers CUDA-graph capture on top. The cache key is
content-addressed. A 10-char hash of environment, config, and source picks the
cache directory. One compilation is reused across all batch sizes via guard
dropping.

**CUDA graphs.** A planner precomputes every valid capture key. A capture engine
captures each graph once. It captures PIECEWISE first, then FULL. PIECEWISE has
larger activations. Capturing it first lets FULL fit in the already-pooled
buffers. Replay copies no inputs. A profile run measures memory so the engine can
leave headroom for the cache.

**Orthogonality.** These two subsystems support every model runner per GPU. DP
synced batch descriptors keep capture keys consistent across DP ranks. Each rank
captures its own graph against its own TP and PP shards. (Contracts:
distributed-compile §6, §7, §8.)

## 22. KV disaggregation

Disaggregation splits the decode from the prefill across nodes. A KV connector
carries the cache between them.

The connector is one class split two ways:

- **Scheduler side** (`scheduler.py:176`). It makes metadata and routing decisions.
  The key routing call is `get_num_new_matched_tokens`. It returns how many
  tokens beyond the current cursor exist in the external store.
- **Worker side** (`gpu_worker.py:862`). It moves the bytes. It loads and saves
  KV layers around each attention forward.

They bridge with a metadata round-trip each step. The move is a no-op when
transfer is off. Most connectors work under either runner. A growing subset
asserts V2 at construction. (Contracts: distributed-compile §5, scheduling §6.)

## 23. Model framework and the models package

The model framework wires any HF model with one class. A model is a stack of
mixins. One concern per mixin:

- `Base` — foundation. Owns the HF model, config, and TP/PP/quant state.
- `CausalMixin` — LM head and logits processor.
- `MoEMixin` — detects and fuses MoE blocks.
- `EmbeddingMixin` / `SequenceClassificationMixin` — pooled heads.
- `MultiModalMixin` — towers and M-RoPE.

A concrete class stacks the mixins, then the framework boots it. Bootstrap
replaces `nn.Linear` with the TP variant, swaps embeddings, and hands blocks to
the fusers. Attention wires one `Attention` layer per module. The weight name,
attention layout, and KV geometry are internal to the framework.

**The models package.** `vllm/models/` hosts the fork's custom models:
DeepSeek V3.2/4, Kimi K3, MiniMax M3, HY V4, Inkling, GLM, Qwen4-Exp, and
Dots3. Each is a subpackage split by accelerator. One public entry point
dispatches on the platform.

**Registry.** The registry is **not** in the models package. It lives in
`model_executor/models/registry.py`. It maps each HF architecture string to one
lazily-imported class. It runs model inspection in a subprocess so CUDA stays out
of forked workers.

**Chat templates are not in the models package.** They live in the tokenizer and
renderer layer, driven by the model config. (Contracts: crosscutting §1.)

## 24. LoRA

LoRA adds adapters to frozen base weights. The engine loads adapters on demand.
It activates up to `max_loras` at once. It applies them per token.

**Loading.** `PEFTHelper` reads the HF PEFT adapter. `LoRAModel` maps module to
weight pair. `LoRALayerWeights` holds one A/B pair.

**Activation.** `LoRAModelManager` keeps two LRU caches. One holds registered
adapters. The other holds active adapters, capped at `lora_slots=max_loras`. It
swaps each base layer for its `*WithLoRA` twin. It packs the active adapters into
one stacked buffer.

**Application.** `punica` applies the correction at forward. It routes each token
to its own slot. The wrapped layer calls `add_lora_linear`. LoRA is one of the
capabilities the mixin framework declares. (Contracts: crosscutting §2.)

## 25. Multimodal input

Multimodal input makes the model see media. The model is passive. A registry
turns raw media into a batched input.

**Pipeline.**

1. Parse raw media into per-modality items.
2. Hash the framed bytes so distinct media never share a cache key.
3. Invoke the HF processor to build kwargs.
4. Rewrite the prompt. Mark where each item's tokens belong with a
   `PlaceholderRange`.
5. Batch the variable-length features.
6. Cache across the process boundary. The P0 cache is frontend. The P1 cache is
   receiver. The miss is recoverable, not fatal.

The runner consumes the `mm_kwargs`. It dispatches to the encoder towers. The
budget comes out of the same GPU memory the engine reserves. (Contracts:
crosscutting §3.)

## 26. Tokenizers

Every tokenizer implements one interface: `TokenizerLike`. The engine, renderer,
detokenizer, and grammar code all consume it uniformly. The loader is
`cached_tokenizer_from_config`.

**Concrete classes.** `CachedHfTokenizer` is the default. `MistralTokenizer` wraps
a tokenizer library. `KimiAudioTokenizer` is TikToken based. The fork adds custom
DeepSeek and Kimi tokenizers that swap their chat template in place.

**Streaming.** `detokenizer_utils.py` decodes token by token. It returns the new
tokens, the new text, and two offsets. The offsets defeat the space-add heuristic
of the plain decode. (Contracts: crosscutting §5.)

## 27. Guided output

Guided output constrains the model to a grammar. Two halves meet at one seam.

- **Frontend: the parser.** `structured_outputs_to_format` maps the request to an
  xgrammar, regex, or JSON schema. `adjust_request` rewrites the request into a
  structural-tag grammar.
- **Backend: the manager.** `grammar_bitmask` returns a per-token torch bitmask of
  legally emittable tokens. The runner applies it to the logits.

The grammar is per-request. The backend is per-server. (Contracts: crosscutting §6.)

## 28. Reasoning and tool parsing

Reasoning models think before they answer. The engine splits thinking from
content.

**Reasoning parser.** It reports the thinking markers. Each step it answers two
questions: is thinking done, and what is the content so far. The streaming
answer is O(delta). It never re-scans the whole sequence. The end detection is a
hot path. So it is fast.

**Tool parser.** A parser turns a tool-call string into typed tool calls. A
registry holds 52 names. The parser can be stateless (non-streaming) or stateful
(streaming, it diffs the partial output). It also exposes a structural tag so the
backend can enforce the tool envelope.

The serving layer composes a reasoning parser and a tool parser into one object.
The grammar backend uses the reasoning end to time where the grammar starts.
(Contracts: crosscutting §4, §7.)

## 29. Platform abstraction

The platform is one object selected at import time. Every module asks it questions.
This keeps vendor checks in one place.

**Selection.** `resolve_current_platform_cls_qualname` runs each detector.
`_current_platform` is created lazily. A plugin function per accelerator provides
the class.

**The interface.** `current_platform` answers predicates. It has
`is_cuda`, `supports_fp8`, and `get_attn_backend_cls`. Each platform subclass
chooses kernels. `CudaPlatform` imports the CUDA stable libs. `RocmPlatform`
chooses quant methods for the AMD kernels. `CpuPlatform` picks AVX kernels.

**Supporting utils.** The platform package ships name resolution, lazy loaders,
KV-cache dtype helpers, and tensor utilities. Every area uses them. (Contracts:
crosscutting §8.)

## 30. Design principles

The code shows a few repeated choices. These are the design principles.

1. **One message across each boundary.** Each process talks to its neighbor over
   one contract. It serializes with msgspec. It keeps the loop off the client.
2. **The frontend owns I/O. The core owns the loop. The worker owns the model.**
   Each layer has one job.
3. **The graph shape lives in config.** One config object drives the graph. A
   content hash makes the graph reusable.
4. **Payload changes, decision stays.** The V1-vs-MRV2 switch changes only the
   payload shape. It does not change the scheduling decision.
5. **Prefill and decode unify in the runner.** The runner handles both. It splits
   them only at the kernel.
6. **Reuse everywhere.** Prefix caching shares blocks. Content-addressed compile
   shares graphs. Structured serialization shrinks messages.
7. **Correctness over speed, when they collide.** Preemption keeps the queue
   moving. Speculate-only draft tokens stay uncached. Stop-string checking keeps
   the earliest match.
8. **Honest gaps.** The notes say when a symbol is absent. They do not invent an
   MRV2 module. The contract docs flag silent seams.

## 31. Appendix A: contract cross-reference

The synthesis produced seven contract documents. Each names the classes and line
numbers that cross one cluster of boundaries.

| Doc | Cluster | Key boundary |
|---|---|---|
| `contracts-serving-engine.md` | API <-> engine-core | `EngineCoreClient` over ZMQ/msgpack |
| `contracts-scheduling.md` | core loop -> worker | `SchedulerOutput` -> `execute_model` |
| `contracts-inputs.md` | frontend -> engine | `PromptType` -> `EngineCoreRequest` |
| `contracts-model-execution.md` | worker -> layers | `ExecuteModelState`, impl/builder/ops |
| `contracts-sampling.md` | runner -> engine core | logits -> token -> `RequestOutput` |
| `contracts-distributed-compile.md` | across ranks/compile | process groups, CUDA graphs |
| `contracts-crosscutting.md` | subsystems -> engine | registry, platform, grammar |

The top-level architecture that ties them together is
`synthesis/architecture.md`.

## 32. Appendix B: notes index

Each note is one agent deep-dive. The notes live in `notes/`. The manifest that
drove the swarm is `areas.json`. The leaf areas are:

`ap-01..05` (API surfaces), `eng-01..10` (engine core), `in-01..03` (inputs),
`at-01..03` (attention), `wk-01..05` (worker + runner), `bd-01..03` (backend,
sampling, CUDA graphs), `sp-01..04` (sampling + sequences), `cf-01..03`
(config), `cp-01` (compilation), `di-01..05` (distributed), `qu-01` (quant),
`lin-01..03` (linear + RoPE), `moe-01..02` (MoE), `md-01..04` (models + framework),
`ot-01..07` (LoRA, multimodal, tools, tokenizer, grammar, reasoning, platform).

The full set of notes is read by the contract authors. This report summarizes
their combined findings.

---

## Honesty note

Every claim in this report traces to a note in `notes/` or a contract in
`synthesis/`. Where the notes are silent on a seam, the contract docs say so.
Where a symbol named in the task is absent (for example `V1Inputs`,
`V1AttentionMetadata`, `Sequence`), this report names the real equivalent. MRV2 is
not a symbol in the tree. It is the `gpu/model_runner.py` file and the
`use_v2_model_runner` flag.
