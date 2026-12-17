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

## The whole system in one picture

```mermaid
flowchart TD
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

## The life of one request

```mermaid
sequenceDiagram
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

And the core of the scheduler, in one picture of numbers: each request has `num_tokens` (prompt plus generated) and `num_computed_tokens` (KV already in cache). Every step gives each request up to `num_tokens - num_computed_tokens` new tokens, until the step budget `max_num_batched_tokens` is used up. A long prompt simply takes several steps (chunked prefill). A decoding request takes 1 token per step (or 1 + k with speculative decoding).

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

---

The 14 sections follow, in reading order.
