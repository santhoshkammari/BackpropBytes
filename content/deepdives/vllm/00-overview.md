# vLLM, the whole system: a deep dive from the code

> Source: vLLM `main` at commit ee7be14 (`ee7be144007df27888dc39ec1198da74810a85c1`, 17 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the vLLM repo and measured every folder.
2. We cut the code into 13 subsystems.
3. One writer agent took each subsystem. It read the code in depth and wrote one section.
4. A 14th writer built the full source tree.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What vLLM is, in one line

vLLM is a server that runs large language models on GPUs. It serves many users at the same time, and it keeps the GPU busy all the time.

## The 5 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **Paged KV cache** | GPU memory for keys and values (KV) is cut into small fixed blocks, like pages in an operating system. A request gets blocks only when it needs them. No memory is held "just in case". | §04, §06 |
| **Continuous batching with a token budget** | There are no separate "prefill" and "decode" phases. Each step has a token budget. The scheduler fills it with new tokens from many requests. Requests join and leave the batch at every step. | §03 |
| **Prefix caching** | Every full KV block gets a hash of all tokens before it. A new request with the same start (same system prompt, same chat history) reuses those blocks and skips that compute. | §04 |
| **Split processes** | Python can run only one thread at a time (the GIL). So HTTP, tokenizing and detokenizing run in one process, and scheduling plus GPU control run in another process (EngineCore). They talk over ZMQ sockets. | §02 |
| **Compiled, graph-replayed model** | The model is traced once with `torch.compile`, cut into pieces at attention, and recorded as CUDA graphs. At run time vLLM replays the graphs, so the CPU does almost no work per layer. | §11 |

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Two requests map their logical KV blocks to blocks in one GPU pool through block tables. Both use physical blocks 3 and 5 for the shared system prompt. Block 0 is a null placeholder and free blocks wait in the pool."><title>Two requests map their logical KV blocks to blocks in one GPU pool through block tables. Both use physical blocks 3 and 5 for the shared system prompt. Block 0 is a null placeholder and free blocks wait in the pool.</title><desc>Block tables let a request use any free blocks; A and B point to the same two blocks for the same system prompt.</desc>
<defs><marker id="vl00aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl00ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Paged KV cache + prefix caching</text>
<text class="s m" x="20" y="84">Request A</text>
<rect class="bxo" x="110" y="64" width="110" height="30" rx="5"/>
<text class="s" x="165" y="83.2" text-anchor="middle">system 1</text>
<rect class="bxo" x="230" y="64" width="110" height="30" rx="5"/>
<text class="s" x="285" y="83.2" text-anchor="middle">system 2</text>
<rect class="bxa" x="350" y="64" width="110" height="30" rx="5"/>
<text class="s" x="405" y="83.2" text-anchor="middle">question A</text>
<text class="s m" x="20" y="246">Request B</text>
<rect class="bxo" x="110" y="226" width="110" height="30" rx="5"/>
<text class="s" x="165" y="245.2" text-anchor="middle">system 1</text>
<rect class="bxo" x="230" y="226" width="110" height="30" rx="5"/>
<text class="s" x="285" y="245.2" text-anchor="middle">system 2</text>
<rect class="bxa" x="350" y="226" width="110" height="30" rx="5"/>
<text class="s" x="405" y="245.2" text-anchor="middle">question B</text>
<rect class="bx" x="20" y="140" width="44" height="34"/>
<text class="s mono m" x="42" y="162" text-anchor="middle">0</text>
<rect class="bx dash" x="64" y="140" width="44" height="34"/>
<text class="s mono" x="86" y="162" text-anchor="middle">1</text>
<rect class="bx dash" x="108" y="140" width="44" height="34"/>
<text class="s mono" x="130" y="162" text-anchor="middle">2</text>
<rect class="bxo" x="152" y="140" width="44" height="34"/>
<text class="s mono" x="174" y="162" text-anchor="middle">3</text>
<rect class="bx dash" x="196" y="140" width="44" height="34"/>
<text class="s mono" x="218" y="162" text-anchor="middle">4</text>
<rect class="bxo" x="240" y="140" width="44" height="34"/>
<text class="s mono" x="262" y="162" text-anchor="middle">5</text>
<rect class="bx dash" x="284" y="140" width="44" height="34"/>
<text class="s mono" x="306" y="162" text-anchor="middle">6</text>
<rect class="bx dash" x="328" y="140" width="44" height="34"/>
<text class="s mono" x="350" y="162" text-anchor="middle">7</text>
<rect class="bxa" x="372" y="140" width="44" height="34"/>
<text class="s mono" x="394" y="162" text-anchor="middle">8</text>
<rect class="bxa" x="416" y="140" width="44" height="34"/>
<text class="s mono" x="438" y="162" text-anchor="middle">9</text>
<path class="lo" d="M165,94 L174,138" marker-end="url(#vl00ao)"/>
<path class="lo" d="M285,94 L262,138" marker-end="url(#vl00ao)"/>
<path class="la" d="M405,94 L394,138" marker-end="url(#vl00aa)"/>
<path class="lo" d="M165,226 L174,176" marker-end="url(#vl00ao)"/>
<path class="lo" d="M285,226 L262,176" marker-end="url(#vl00ao)"/>
<path class="la" d="M405,226 L438,176" marker-end="url(#vl00aa)"/>
<text class="s m" x="20" y="132">GPU block pool</text>
<text class="s ok" x="20" y="282">Blocks 3, 5: same hash, so A and B share them.</text>
<text class="s m" x="20" y="302">Block 0: null placeholder. Dashed: free.</text>
</svg>
<figcaption>Block tables let a request use any free blocks; A and B point to the same two blocks for the same system prompt.</figcaption>
</figure>

## The whole system in one picture

```mermaid
flowchart TD
    accTitle: The whole system in one picture
    accDescr: Flowchart: User code: LLM.generate(); HTTP client: POST /v1/chat/completions; API server: FastAPI routes; Frontend process; Renderer: chat template, tokenizer, media; ...
    U1["User code: LLM.generate()"] --> FE
    U2["HTTP client: POST /v1/chat/completions"] --> API["API server: FastAPI routes"]
    API --> FE
    subgraph FEP["Frontend process"]
        FE["Renderer: chat template, tokenizer, media"]
        IP["InputProcessor: build EngineCoreRequest"]
        CL["EngineCoreClient"]
        OP["OutputProcessor: detokenize, stop strings, logprobs"]
        FE --> IP --> CL
    end
    CL -- "ZMQ, msgpack requests" --> EC
    subgraph ECP["EngineCore process"]
        EC["Busy loop: schedule, execute, update"]
        SCH["Scheduler: token budget, queues, preemption"]
        KVM["KVCacheManager: block pool, prefix cache"]
        EC --> SCH --> KVM
        EC --> EXE["Executor"]
    end
    EXE -- "shared memory message queue" --> WK
    subgraph WKP["Worker, one per GPU"]
        WK["Worker"]
        MR["GPU model runner: inputs, CUDA graphs"]
        MOD["Model: layers, quantized linear, MoE"]
        ATT["Attention backend: paged KV read and write"]
        SMP["Sampler, rejection sampler, grammar mask"]
        WK --> MR --> MOD --> ATT
        MR --> SMP
    end
    SMP -- "sampled token ids" --> EC
    EC -- "ZMQ, msgpack outputs" --> OP
    OP --> API
    OP --> U1
```

**How to read it.** A request goes down the left side. It is turned into token IDs in the frontend. It crosses to the EngineCore. The scheduler gives it a place in the next step and KV blocks. The worker runs the model on the GPU. The sampler picks the next token. The token goes back up, is turned into text, and is streamed to the user. This loop repeats once per generated token.

## The processes

| Setup | Processes | Note |
| - | - | - |
| 1 GPU, `vllm serve` | 2: API server and EngineCore | The worker runs **inside** EngineCore (`UniProcExecutor`), because `world_size == 1` selects the "uni" backend. §02 |
| N GPUs, tensor or pipeline parallel | 2 + N: API server, EngineCore, one worker per GPU | `MultiprocExecutor` starts the workers and broadcasts each call through a shared-memory `MessageQueue`. §05 |
| Data parallel (DP) | One EngineCore per DP rank, plus a `DPCoordinator` | Each DP rank has its own scheduler. Idle ranks run dummy batches so MoE collectives do not hang. §10 |
| Many API servers | `--api-server-count` front processes | They share one set of engines. §01, §02 |

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="Left: with one GPU there are two processes, the API server and EngineCore, and the worker runs inside EngineCore through UniProcExecutor. Right: with N GPUs, MultiprocExecutor in EngineCore starts N worker processes and talks to them through a shared-memory MessageQueue."><title>Left: with one GPU there are two processes, the API server and EngineCore, and the worker runs inside EngineCore through UniProcExecutor. Right: with N GPUs, MultiprocExecutor in EngineCore starts N worker processes and talks to them through a shared-memory MessageQueue.</title><desc>One GPU: the worker lives inside EngineCore. N GPUs: EngineCore starts one worker process per GPU.</desc>
<defs><marker id="vl00b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl00ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">1 GPU: 2 processes</text>
<text class="h" x="360" y="22" text-anchor="middle">N GPUs: 2 + N</text>
<line class="gr" x1="240" y1="8" x2="240" y2="362"/>
<rect class="bx" x="20" y="38" width="200" height="46" rx="5"/>
<text x="120" y="56.9" text-anchor="middle">API server</text>
<text class="s m" x="120" y="74.9" text-anchor="middle">AsyncLLM, tokenizer</text>
<path class="la" d="M100,84 V118" marker-end="url(#vl00ba)"/>
<path class="ln" d="M140,120 V86" marker-end="url(#vl00b)"/>
<text class="s m" x="148" y="106">ZMQ</text>
<rect class="bx" x="260" y="38" width="200" height="46" rx="5"/>
<text x="360" y="56.9" text-anchor="middle">API server</text>
<text class="s m" x="360" y="74.9" text-anchor="middle">AsyncLLM, tokenizer</text>
<path class="la" d="M340,84 V118" marker-end="url(#vl00ba)"/>
<path class="ln" d="M380,120 V86" marker-end="url(#vl00b)"/>
<text class="s m" x="388" y="106">ZMQ</text>
<rect class="bxa" x="20" y="120" width="200" height="226" rx="6"/>
<text class="s ac" x="120" y="142" text-anchor="middle">EngineCore process</text>
<rect class="bx" x="36" y="154" width="168" height="34" rx="5"/>
<text class="s" x="120" y="175.2" text-anchor="middle">Scheduler</text>
<rect class="bx" x="36" y="200" width="168" height="34" rx="5"/>
<text class="s mono" x="120" y="221.2" text-anchor="middle">UniProcExecutor</text>
<path class="ln" d="M120,234 V250" marker-end="url(#vl00b)"/>
<rect class="bxo" x="36" y="252" width="168" height="46" rx="5"/>
<text x="120" y="270.9" text-anchor="middle">Worker</text>
<text class="s m" x="120" y="288.9" text-anchor="middle">runs in this process</text>
<text class="s mono m" x="120" y="330" text-anchor="middle">world_size == 1</text>
<rect class="bxa" x="260" y="120" width="200" height="120" rx="6"/>
<text class="s ac" x="360" y="142" text-anchor="middle">EngineCore process</text>
<rect class="bx" x="276" y="154" width="168" height="34" rx="5"/>
<text class="s" x="360" y="175.2" text-anchor="middle">Scheduler</text>
<rect class="bx" x="276" y="196" width="168" height="34" rx="5"/>
<text class="s mono" x="360" y="217.2" text-anchor="middle">MultiprocExecutor</text>
<path class="ln" d="M360,230 V248" marker-end="url(#vl00b)"/>
<rect class="bx" x="276" y="250" width="168" height="28" rx="5"/>
<text class="s mono" x="360" y="268.2" text-anchor="middle">MessageQueue (shm)</text>
<path class="ln" d="M300,278 V294" marker-end="url(#vl00b)"/>
<path class="ln" d="M360,278 V294" marker-end="url(#vl00b)"/>
<path class="ln" d="M420,278 V294" marker-end="url(#vl00b)"/>
<rect class="bxo" x="262" y="296" width="76" height="46" rx="5"/>
<text x="300" y="314.9" text-anchor="middle">Worker</text>
<text class="s m" x="300" y="332.9" text-anchor="middle">GPU 0</text>
<rect class="bx" x="342" y="296" width="36" height="46" rx="5"/>
<text x="360" y="323.9" text-anchor="middle">…</text>
<rect class="bxo" x="382" y="296" width="76" height="46" rx="5"/>
<text x="420" y="314.9" text-anchor="middle">Worker</text>
<text class="s m" x="420" y="332.9" text-anchor="middle">GPU N-1</text>
<text class="s m" x="360" y="362" text-anchor="middle">one process per GPU</text>
</svg>
<figcaption>One GPU: the worker lives inside EngineCore. N GPUs: EngineCore starts one worker process per GPU.</figcaption>
</figure>

## The life of one request

```mermaid
sequenceDiagram
    accTitle: The life of one request
    accDescr: Sequence: POST chat completion; chat template, tokenize, build EngineCoreRequest; add request over ZMQ; add to waiting queue, hash prompt blocks; schedule(); ...
    participant C as Client
    participant A as API server and AsyncLLM
    participant E as EngineCore
    participant S as Scheduler and KV manager
    participant W as Worker and GPU
    C->>A: POST chat completion
    A->>A: chat template, tokenize, build EngineCoreRequest
    A->>E: add request over ZMQ
    E->>S: add to waiting queue, hash prompt blocks
    loop every engine step
        E->>S: schedule()
        S->>S: reuse cached prefix blocks, allocate new blocks
        E->>W: execute_model(SchedulerOutput)
        W->>W: build inputs, run model, write KV into blocks
        E->>W: sample_tokens(grammar bitmask)
        W-->>E: sampled token ids
        E->>S: update_from_output(): append token, check stop
        E-->>A: EngineCoreOutputs
        A-->>C: stream text delta
    end
    S->>S: request finished, free blocks, keep hashes
```

## One engine step, as pseudocode

This is a simplified view of `EngineCore.step()` (`vllm/v1/engine/core.py`). Real code overlaps steps and runs some parts async.

```python
# Simplified. The real loop is EngineCoreProc.run_busy_loop() -> step().
def engine_step(scheduler, executor):
    # 1. Pick who runs and how many tokens each gets (token budget).
    sched_out = scheduler.schedule()          # also allocates KV blocks

    # 2. Forward pass on every GPU worker. Returns quickly (non-blocking).
    future = executor.execute_model(sched_out, non_block=True)

    # 3. Grammar masks are built on CPU while the GPU runs.
    grammar = scheduler.get_grammar_bitmask(sched_out)

    # 4. Logits -> tokens (penalties, temperature, top-k/p, spec-decode checks).
    model_out = executor.sample_tokens(grammar)

    # 5. Append tokens, check EOS / max_tokens, free finished requests' blocks.
    engine_outputs = scheduler.update_from_output(sched_out, model_out)
    return engine_outputs                     # sent to the frontend over ZMQ
```

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="One engine step in time order. The CPU runs schedule, then starts the forward pass without blocking, builds the grammar bitmask while the GPU runs, the GPU samples tokens, and the CPU runs update_from_output and sends outputs over ZMQ."><title>One engine step in time order. The CPU runs schedule, then starts the forward pass without blocking, builds the grammar bitmask while the GPU runs, the GPU samples tokens, and the CPU runs update_from_output and sends outputs over ZMQ.</title><desc>The forward pass starts without blocking, so the CPU builds grammar masks while the GPU works.</desc>
<defs><marker id="vl00c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl00ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl00co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="130" y="22" text-anchor="middle">CPU: EngineCore</text>
<text class="h" x="360" y="22" text-anchor="middle">GPU: workers</text>
<line class="gr" x1="245" y1="34" x2="245" y2="352"/>
<rect class="bxa" x="30" y="40" width="200" height="46" rx="5"/>
<text x="130" y="58.9" text-anchor="middle">1 schedule()</text>
<text class="s m" x="130" y="76.9" text-anchor="middle">allocates KV blocks</text>
<path class="la" d="M230,63 C260,63 260,100 268,108" marker-end="url(#vl00ca)"/>
<text class="s m" x="256" y="74">non_block</text>
<rect class="bxa" x="270" y="100" width="190" height="96" rx="5"/>
<text x="365" y="134.9" text-anchor="middle">2 execute_model()</text>
<text class="s m" x="365" y="152.9" text-anchor="middle">forward pass</text>
<text class="s m" x="365" y="170.9" text-anchor="middle">writes KV into blocks</text>
<rect class="bxo" x="30" y="110" width="200" height="60" rx="5"/>
<text class="s" x="130" y="136.2" text-anchor="middle">3 get_grammar_bitmask()</text>
<text class="s ok" x="130" y="152.2" text-anchor="middle">while the GPU runs</text>
<path class="ln" d="M230,160 C252,160 250,214 268,220" marker-end="url(#vl00c)"/>
<text class="s m" x="196" y="200">bitmask</text>
<rect class="bxa" x="270" y="210" width="190" height="50" rx="5"/>
<text x="365" y="230.9" text-anchor="middle">4 sample_tokens()</text>
<text class="s m" x="365" y="248.9" text-anchor="middle">logits → token ids</text>
<path class="lo" d="M270,250 C250,250 248,284 232,290" marker-end="url(#vl00co)"/>
<text class="s ok" x="282" y="284">token ids</text>
<rect class="bxa" x="30" y="270" width="200" height="66" rx="5"/>
<text class="s" x="130" y="291.2" text-anchor="middle">5 update_from_output()</text>
<text class="s m" x="130" y="307.2" text-anchor="middle">append token, check stop,</text>
<text class="s m" x="130" y="323.2" text-anchor="middle">free finished blocks</text>
<path class="la" d="M130,336 V364" marker-end="url(#vl00ca)"/>
<text class="s ac" x="130" y="384" text-anchor="middle">EngineCoreOutputs → frontend (ZMQ)</text>
<text class="s m" x="470" y="384" text-anchor="end">time ↓</text>
</svg>
<figcaption>The forward pass starts without blocking, so the CPU builds grammar masks while the GPU works.</figcaption>
</figure>

And the core of the scheduler, in one picture of numbers: each request has `num_tokens` (prompt plus generated) and `num_computed_tokens` (KV already in cache). Every step gives each request up to `num_tokens - num_computed_tokens` new tokens, until the step budget `max_num_batched_tokens` is used up. A long prompt simply takes several steps (chunked prefill). A decoding request takes 1 token per step (or 1 + k with speculative decoding).

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="A toy token budget of 8 tokens per step over 4 steps. Request B decodes 1 token each step. Request A&#x27;s 10-token prompt is split over steps 1 and 2. C joins in step 2 with 3 prompt tokens, D in step 3 with 5. After prefill each request takes 1 token per step."><title>A toy token budget of 8 tokens per step over 4 steps. Request B decodes 1 token each step. Request A's 10-token prompt is split over steps 1 and 2. C joins in step 2 with 3 prompt tokens, D in step 3 with 5. After prefill each request takes 1 token per step.</title><desc>Each step fills the budget: A's long prompt is cut into chunks, decoding requests take 1 token, and new requests join at any step.</desc>
<text class="h" x="20" y="22">Toy budget: 8 tokens per step</text>
<text class="s m" x="20" y="62">step 1</text>
<rect class="bxo" x="76" y="42" width="28" height="30"/>
<text class="mono s" x="90" y="62" text-anchor="middle">B</text>
<rect class="bxa" x="104" y="42" width="28" height="30"/>
<text class="mono s" x="118" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="132" y="42" width="28" height="30"/>
<text class="mono s" x="146" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="160" y="42" width="28" height="30"/>
<text class="mono s" x="174" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="188" y="42" width="28" height="30"/>
<text class="mono s" x="202" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="216" y="42" width="28" height="30"/>
<text class="mono s" x="230" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="244" y="42" width="28" height="30"/>
<text class="mono s" x="258" y="62" text-anchor="middle">A</text>
<rect class="bxa" x="272" y="42" width="28" height="30"/>
<text class="mono s" x="286" y="62" text-anchor="middle">A</text>
<text class="s" x="312" y="62">A: 7 of 10 prompt</text>
<text class="s m" x="20" y="114">step 2</text>
<rect class="bxo" x="76" y="94" width="28" height="30"/>
<text class="mono s" x="90" y="114" text-anchor="middle">B</text>
<rect class="bxa" x="104" y="94" width="28" height="30"/>
<text class="mono s" x="118" y="114" text-anchor="middle">A</text>
<rect class="bxa" x="132" y="94" width="28" height="30"/>
<text class="mono s" x="146" y="114" text-anchor="middle">A</text>
<rect class="bxa" x="160" y="94" width="28" height="30"/>
<text class="mono s" x="174" y="114" text-anchor="middle">A</text>
<rect class="bxa" x="188" y="94" width="28" height="30"/>
<text class="mono s" x="202" y="114" text-anchor="middle">C</text>
<rect class="bxa" x="216" y="94" width="28" height="30"/>
<text class="mono s" x="230" y="114" text-anchor="middle">C</text>
<rect class="bxa" x="244" y="94" width="28" height="30"/>
<text class="mono s" x="258" y="114" text-anchor="middle">C</text>
<rect class="bx dash" x="272" y="94" width="28" height="30"/>
<text class="s" x="312" y="114">A: last 3; C joins</text>
<text class="s m" x="20" y="166">step 3</text>
<rect class="bxo" x="76" y="146" width="28" height="30"/>
<text class="mono s" x="90" y="166" text-anchor="middle">B</text>
<rect class="bxo" x="104" y="146" width="28" height="30"/>
<text class="mono s" x="118" y="166" text-anchor="middle">A</text>
<rect class="bxo" x="132" y="146" width="28" height="30"/>
<text class="mono s" x="146" y="166" text-anchor="middle">C</text>
<rect class="bxa" x="160" y="146" width="28" height="30"/>
<text class="mono s" x="174" y="166" text-anchor="middle">D</text>
<rect class="bxa" x="188" y="146" width="28" height="30"/>
<text class="mono s" x="202" y="166" text-anchor="middle">D</text>
<rect class="bxa" x="216" y="146" width="28" height="30"/>
<text class="mono s" x="230" y="166" text-anchor="middle">D</text>
<rect class="bxa" x="244" y="146" width="28" height="30"/>
<text class="mono s" x="258" y="166" text-anchor="middle">D</text>
<rect class="bxa" x="272" y="146" width="28" height="30"/>
<text class="mono s" x="286" y="166" text-anchor="middle">D</text>
<text class="s" x="312" y="166">D joins: 5 prompt</text>
<text class="s m" x="20" y="218">step 4</text>
<rect class="bxo" x="76" y="198" width="28" height="30"/>
<text class="mono s" x="90" y="218" text-anchor="middle">B</text>
<rect class="bxo" x="104" y="198" width="28" height="30"/>
<text class="mono s" x="118" y="218" text-anchor="middle">A</text>
<rect class="bxo" x="132" y="198" width="28" height="30"/>
<text class="mono s" x="146" y="218" text-anchor="middle">C</text>
<rect class="bxo" x="160" y="198" width="28" height="30"/>
<text class="mono s" x="174" y="218" text-anchor="middle">D</text>
<rect class="bx dash" x="188" y="198" width="28" height="30"/>
<rect class="bx dash" x="216" y="198" width="28" height="30"/>
<rect class="bx dash" x="244" y="198" width="28" height="30"/>
<rect class="bx dash" x="272" y="198" width="28" height="30"/>
<text class="s" x="312" y="218">all decode 1 each</text>
<rect class="bxa" x="20" y="262" width="16" height="16"/>
<text class="s" x="42" y="275">prompt</text>
<rect class="bxo" x="110" y="262" width="16" height="16"/>
<text class="s" x="132" y="275">decode (1)</text>
<rect class="bx dash" x="232" y="262" width="16" height="16"/>
<text class="s" x="254" y="275">unused</text>
<text class="s m" x="20" y="304">Long prompt over many steps = chunked prefill.</text>
</svg>
<figcaption>Each step fills the budget: A's long prompt is cut into chunks, decoding requests take 1 token, and new requests join at any step.</figcaption>
</figure>

## Where each part lives

| § | Section | The question it answers | Main code |
| - | - | - | - |
| 01 | Entrypoints and input processing | How does a prompt or HTTP call become a request? | `vllm/entrypoints/`, `vllm/renderers/`, `vllm/v1/engine/input_processor.py` |
| 02 | The engine | Which processes exist, and how does the main loop run? | `vllm/v1/engine/` |
| 03 | The scheduler | Who runs in this step, and with how many tokens? | `vllm/v1/core/sched/` |
| 04 | KV cache management | How is GPU memory for K and V given out and reused? | `vllm/v1/core/kv_cache_manager.py`, `block_pool.py` |
| 05 | Executor, workers, model runner | How does one step run on the GPU? | `vllm/v1/executor/`, `vllm/v1/worker/gpu/` |
| 06 | Attention backends | How is attention computed over paged KV? | `vllm/v1/attention/`, `csrc/attention/` |
| 07 | Models and weight loading | How does a model name become sharded weights on GPU? | `vllm/model_executor/`, `vllm/models/` |
| 08 | Quantization and kernels | How do FP8, INT4 and friends run fast? | `vllm/model_executor/layers/quantization/`, `csrc/quantization/` |
| 09 | Sampling, structured output, spec decode | How are logits turned into tokens? | `vllm/v1/worker/gpu/sample/`, `vllm/v1/structured_output/`, `vllm/v1/worker/gpu/spec_decode/` |
| 10 | Distributed, disaggregated prefill, KV offload | How does one model run on many GPUs or machines? | `vllm/distributed/`, `vllm/v1/kv_offload/` |
| 11 | torch.compile, CUDA graphs, platforms | Why is each step so cheap on the CPU? | `vllm/compilation/`, `vllm/platforms/` |
| 12 | Config, plugins, observability | How do flags reach the GPU, and what is measured? | `vllm/config/`, `vllm/envs.py`, `vllm/v1/metrics/` |
| 13 | Multimodal and LoRA | How do images and adapters enter the batch? | `vllm/multimodal/`, `vllm/lora/` |
| 14 | The full source tree | Where is everything? | the whole repo |

## How the parts connect

```mermaid
flowchart LR
    accTitle: How the parts connect
    accDescr: Flowchart: 01 Entrypoints; 02 Engine; 12 Config; 03 Scheduler; 04 KV cache; 13 Multimodal and LoRA; ...
    S01["01 Entrypoints"] --> S02["02 Engine"]
    S12["12 Config"] --> S02
    S02 --> S03["03 Scheduler"]
    S03 --> S04["04 KV cache"]
    S13["13 Multimodal and LoRA"] --> S03
    S03 --> S05["05 Worker"]
    S05 --> S07["07 Models"]
    S07 --> S08["08 Quantization"]
    S07 --> S06["06 Attention"]
    S04 --> S06
    S05 --> S09["09 Sampling"]
    S05 --> S11["11 Compile and CUDA graphs"]
    S05 --> S10["10 Distributed"]
    S10 --> S04
    S09 --> S03
```

## Facts at this commit that older blog posts get wrong

These came out of the code reading. Each one is explained in its section.

- **Only the V1 engine exists.** `vllm/engine/llm_engine.py` is a 7-line alias to `vllm/v1/engine/llm_engine.py`. §02
- **A single-GPU server has 2 processes, not 3.** The worker runs inside EngineCore. §02
- **There is only one GPU model runner: "Model Runner V2".** It lives in `vllm/v1/worker/gpu/model_runner.py`. The old `gpu_model_runner.py` is gone. Request state stays on the GPU, and Triton kernels build the inputs there. §05
- **Each step is two calls to the workers:** `execute_model()` (forward pass) and `sample_tokens()` (logits, grammar mask, sampling). §05
- **The classic CUDA `paged_attention_v1/v2` kernels are gone** (only ROCm keeps one). Paged attention now runs inside the backend kernels: FlashAttention varlen, FlashInfer, Triton, MLA. Cascade attention is removed. §06
- **The attention backend override is `--attention-backend`** (`AttentionConfig.backend`), not an environment variable. §06
- **Llama and Qwen2 run through the Transformers backend** (`TransformersForCausalLM`) in the registry. Native examples use `qwen3.py`. A newer `vllm/models/<name>/` layout keeps separate code per hardware type. §07
- **Preemption is always recompute.** Freed blocks are dropped, and the request starts again from the front of the waiting queue. There is no swap to CPU in the scheduler. §03
- **Sampling uses seeded Gumbel-max, not `torch.multinomial`.** The noise comes from a hash of (seed, position, token id). §09
- **Stop strings are checked in the frontend detokenizer**, which then sends an abort to the engine. EOS and `max_tokens` are checked in the engine. `n > 1` is split into child requests in the frontend. §02
- **The physical KV cache is one byte buffer** viewed per layer as `[blocks, heads, block tokens, K and V packed]`. Block 0 is a null placeholder. §04

## Words used in this guide

| Word | Meaning |
| - | - |
| Token | One piece of text (a word part). Models read and write tokens. |
| Prefill | Running the prompt tokens through the model the first time. Many tokens per request. |
| Decode | Making one new token per step for a request. |
| KV cache | The saved keys (K) and values (V) of every past token, per layer. Attention reads them so old tokens are not computed again. |
| Block | A fixed-size piece of the KV cache that holds `block_size` tokens. |
| Block table | For one request, the list of block IDs that hold its tokens, in order. |
| Slot mapping | For each new token in the step, the exact cache slot (block ID × block size + offset) to write its K and V. |
| Step | One loop of schedule → run model → sample → update. |
| Token budget | The max number of tokens in one step (`max_num_batched_tokens`). |
| Preemption | Taking a running request out to free its memory. It runs again later. |
| TP / PP / DP / EP | Tensor, pipeline, data and expert parallel: four ways to split work across GPUs. |
| CUDA graph | A recorded set of GPU kernel launches that can be replayed with one CPU call. |
| Spec decode | A cheap drafter guesses k tokens. The big model checks them all in one pass. |

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Slot mapping with a toy block size of 4. Token 9 is in logical block 2 at offset 1. The block table 7, 2, 9 maps logical block 2 to physical block 9, whose slots are 36 to 39, so token 9 is written to slot 37."><title>Slot mapping with a toy block size of 4. Token 9 is in logical block 2 at offset 1. The block table 7, 2, 9 maps logical block 2 to physical block 9, whose slots are 36 to 39, so token 9 is written to slot 37.</title><desc>Token 9 is in logical block 2 at offset 1; the block table maps that to physical block 9, so its K and V go to slot 9 × 4 + 1 = 37.</desc>
<defs><marker id="vl00e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl00ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Slot mapping (toy block size = 4)</text>
<text class="s m" x="20" y="64">token</text>
<rect class="bx" x="80" y="44" width="30" height="30"/>
<text class="s mono" x="95" y="64" text-anchor="middle">0</text>
<rect class="bx" x="110" y="44" width="30" height="30"/>
<text class="s mono" x="125" y="64" text-anchor="middle">1</text>
<rect class="bx" x="140" y="44" width="30" height="30"/>
<text class="s mono" x="155" y="64" text-anchor="middle">2</text>
<rect class="bx" x="170" y="44" width="30" height="30"/>
<text class="s mono" x="185" y="64" text-anchor="middle">3</text>
<rect class="bx" x="200" y="44" width="30" height="30"/>
<text class="s mono" x="215" y="64" text-anchor="middle">4</text>
<rect class="bx" x="230" y="44" width="30" height="30"/>
<text class="s mono" x="245" y="64" text-anchor="middle">5</text>
<rect class="bx" x="260" y="44" width="30" height="30"/>
<text class="s mono" x="275" y="64" text-anchor="middle">6</text>
<rect class="bx" x="290" y="44" width="30" height="30"/>
<text class="s mono" x="305" y="64" text-anchor="middle">7</text>
<rect class="bx" x="320" y="44" width="30" height="30"/>
<text class="s mono" x="335" y="64" text-anchor="middle">8</text>
<rect class="bxa" x="350" y="44" width="30" height="30"/>
<text class="s mono" x="365" y="64" text-anchor="middle">9</text>
<rect class="bx dash" x="380" y="44" width="30" height="30"/>
<text class="s mono m" x="395" y="64" text-anchor="middle">10</text>
<rect class="bx dash" x="410" y="44" width="30" height="30"/>
<text class="s mono m" x="425" y="64" text-anchor="middle">11</text>
<path class="ln" d="M83,80 v6 h114 v-6"/>
<text class="s m" x="140" y="102" text-anchor="middle">logical 0</text>
<path class="ln" d="M203,80 v6 h114 v-6"/>
<text class="s m" x="260" y="102" text-anchor="middle">logical 1</text>
<path class="ln" d="M323,80 v6 h114 v-6"/>
<text class="s m" x="380" y="102" text-anchor="middle">logical 2</text>
<text class="s m" x="20" y="148">table</text>
<rect class="bx" x="90" y="126" width="100" height="34" rx="5"/>
<text class="mono" x="140" y="147.9" text-anchor="middle">7</text>
<rect class="bx" x="210" y="126" width="100" height="34" rx="5"/>
<text class="mono" x="260" y="147.9" text-anchor="middle">2</text>
<rect class="bxa" x="330" y="126" width="100" height="34" rx="5"/>
<text class="mono" x="380" y="147.9" text-anchor="middle">9</text>
<path class="la" d="M380,108 V124" marker-end="url(#vl00ea)"/>
<text class="s ac" x="392" y="118">index 2</text>
<path class="la" d="M380,160 V196" marker-end="url(#vl00ea)"/>
<text class="s ac" x="392" y="184">block 9</text>
<text class="s m" x="20" y="222">slots</text>
<rect class="bx" x="240" y="200" width="50" height="34"/>
<text class="s mono" x="265" y="222" text-anchor="middle">36</text>
<rect class="bxo" x="290" y="200" width="50" height="34"/>
<text class="s mono" x="315" y="222" text-anchor="middle">37</text>
<rect class="bx" x="340" y="200" width="50" height="34"/>
<text class="s mono" x="365" y="222" text-anchor="middle">38</text>
<rect class="bx" x="390" y="200" width="50" height="34"/>
<text class="s mono" x="415" y="222" text-anchor="middle">39</text>
<text class="s ok" x="290" y="252" text-anchor="middle">offset 1</text>
<text class="s mono" x="20" y="288">block = 9 // 4 = 2,  offset = 9 % 4 = 1</text>
<text class="s mono" x="20" y="310">slot = block ID × block size + offset</text>
<text class="s mono ok" x="20" y="332">slot = 9 × 4 + 1 = 37</text>
</svg>
<figcaption>Token 9 is in logical block 2 at offset 1; the block table maps that to physical block 9, so its K and V go to slot 9 × 4 + 1 = 37.</figcaption>
</figure>

---

The 14 sections follow, in reading order.
