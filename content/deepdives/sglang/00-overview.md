# SGLang, the whole system: a deep dive from the code

> Source: SGLang `main` at commit 326c444 (`326c44467ed7f040b1167f95ee1c71e5aa0ea24d`, 21 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the SGLang repo and measured every folder.
2. We cut the code into 14 subsystems.
3. One writer agent took each subsystem. It read the code in depth and wrote one section.
4. A 15th writer built the full source tree.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What SGLang is, in one line

SGLang is an open-source server that runs large language models and other generative models on GPUs, and it is built around one idea: reuse every token of work that was already done.

The repo is large. At this commit it holds 10,886 Python files and about 3.7 million lines of Python, tests included. The runtime itself (`python/sglang/srt`) is 2,818 files and about 1.25 million lines. The rest is tests, kernels, the Rust router and the docs.

## The 5 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **RadixAttention** | The KV cache is a radix tree of token sequences. A new request walks the tree and keeps every prefix that is already there, so a shared system prompt or chat history is computed once. Nodes are locked while a request uses them, and evicted by policy when memory runs out. | §04 |
| **A scheduler that is its own process** | The HTTP server and tokenizer live in the main process. The scheduler runs in child processes and talks to them over ZMQ sockets. The GPU loop is separated from Python web work. | §01, §02, §03 |
| **Continuous batching with a token budget** | Each step builds one batch from running decode requests plus a prefill slice that fits the token, KV and request budgets. Chunked prefill cuts long prompts into pieces so decode never starves. | §03 |
| **Overlap scheduler** | The CPU prepares and launches the next batch while the GPU is still running the last one, on two CUDA streams. Results of the previous batch are processed in that gap. | §03, §05 |
| **Many parallelism axes at once** | Tensor, pipeline, expert, context and data parallel groups can be combined. Decode can be attention-data-parallel while MoE experts are sharded, and EPLB rebalances experts at run time. | §11 |

## The system in one picture

```mermaid
flowchart TD
  C["Client"] --> H["HTTP server: FastAPI app, OpenAI, Anthropic, Ollama and gRPC routes"]
  H --> T["TokenizerManager: validate, tokenize, preprocess media, track requests"]
  T -->|"ZMQ PUSH"| S["Scheduler: waiting queue, prefill admission, decode batch"]
  S --> W["TpModelWorker and ModelRunner on the GPU"]
  W --> P["KV pool plus RadixCache tree"]
  S -->|"output token ids"| D["DetokenizerManager: incremental detokenize"]
  D -->|"ZMQ PUSH"| T
  T -->|"stream or JSON"| H
  H --> C
  S --> M["Metrics: Prometheus, traces, request logs"]
  R["DP controller or router"] --> S
  F["Prefill scheduler"] -->|"KV transfer over Mooncake, NIXL, MORI and others"| G["Decode scheduler"]
```

The three boxes in the middle are three kinds of process. The HTTP server and `TokenizerManager` run in the main process. Each scheduler rank is a child process, and under PD disaggregation there are separate prefill and decode scheduler groups. The `DetokenizerManager` is another child process. They never share Python objects. They send `msgspec` structs over ZMQ.

## Life of one request

This is the path a `POST /v1/chat/completions` takes. Every step names the code that does it.

1. **HTTP.** The FastAPI route `openai_v1_chat_completions` in `entrypoints/http_server.py` converts the OpenAI body into a `GenerateReqInput` and calls `tokenizer_manager.generate_request`.
2. **Normalize.** `GenerateReqInput.normalize_batch_and_arguments` (`managers/io_struct.py`) turns a single request or a batch into a uniform list. It expands `n`, checks ids and fills defaults. `SamplingParams.__post_init__` and `verify` clean the sampling fields.
3. **Tokenize.** `TokenizerManager._tokenize_one_request` produces a `TokenizedGenerateReqInput`. Text becomes token ids. Images, video and audio are loaded and processed by the multimodal processor. A grammar, if any, is queued in `GrammarManager`.
4. **Dispatch.** `_send_one_request` pushes the tokenized object into the scheduler input socket. The request state lives in `rid_to_state` until the last response arrives.
5. **Admit.** The scheduler's `ingest_requests` calls `handle_generate_request`, which builds or reuses a `Req`. The request goes into the waiting queue.
6. **Match prefix.** `PrefillAdder` calls the tree cache. `RadixCache.match_prefix` walks the radix tree, locks the matched nodes and returns the KV indices. Only the remaining tokens need compute.
7. **Prefill.** `ScheduleBatch.prepare_for_extend` allocates rows and KV slots, builds tensors and calls `ModelRunner.forward`. The model runs and `Sampler` picks one token per request.
8. **Merge to running.** The prefill result joins the running batch. Next steps are `ForwardMode.DECODE` batches, one token per request, with KV appended at `out_cache_loc`.
9. **Decode loop.** `get_next_batch_to_run` chooses prefill or decode each step. `run_batch` launches the forward, and `process_batch_result` appends tokens, checks stop conditions, and streams output.
10. **Retract if full.** When the KV pool is full, `retract_decode` picks victims (longest output first by default), frees or backs up their KV, and puts them back in the waiting queue.
11. **Output.** The scheduler sends `BatchTokenIDOutput` rows to the detokenizer. `DetokenizerManager` decodes incrementally, trims stop strings and sends `BatchStrOutput` back to the tokenizer manager, which assembles the final JSON or SSE chunks.
12. **Finish.** Stop ids, stop strings, max tokens or an abort end the request. The radix nodes are unlocked, the request row is freed, and `rid_to_state` drops it.

## One main-loop step as pseudocode

This is `Scheduler.event_loop_overlap` in `managers/scheduler.py`, simplified.

```python
while not gracefully_exit:
    tick_elastic_scale()
    ingest_requests()                      # ZMQ -> Req objects -> waiting queue
    if paused: record_state(); continue

    if should_process_last_batch_early(last_batch):
        process_batch_result(inflight_steps.popleft())   # CPU work in the GPU gap

    plan = get_next_batch_to_run(running_batch, last_batch)
    running_batch, batch = plan.running_batch, plan.batch_to_run
    if batch:
        result = run_batch(batch)           # launch forward on the GPU stream
        inflight_steps.push((batch.copy(), result))
    else:
        on_idle()

    if last_batch and not processed_early:
        process_batch_result(inflight_steps.popleft())
    last_batch = batch
    invariant_checker.run(BUSY, batch)
```

`get_next_batch_to_run` itself does three things: it merges the last prefill batch into the running batch, tries to build a new prefill batch through `PrefillAdder`, and otherwise runs `update_running_batch` for decode. `update_running_batch` may retract requests when `check_decode_mem` fails.

## The section map

| § | Section | Covers |
| - | - | - |
| 01 | Entrypoints and the HTTP server | `entrypoints/`, `http_server.py`, `engine.py`, process launch |
| 02 | Tokenizer manager and request IO | `tokenizer_manager.py`, `io_struct.py`, `detokenizer_manager.py` |
| 03 | The scheduler | `scheduler.py`, `schedule_batch.py`, `schedule_policies/`, admission and retraction |
| 04 | KV cache and RadixAttention | `mem_cache/`, radix tree, allocators, pools, HiCache tiers |
| 05 | Model runner and CUDA graphs | `model_executor/`, `ForwardBatch`, eager and graph runners |
| 06 | Attention backends | `layers/attention/`, `RadixAttention`, FlashInfer, FlashAttention, Triton, MLA, DSA |
| 07 | Models and weight loading | `models/`, `model_loader/`, quantization, `layers/linear.py` |
| 08 | Sampling and constrained decoding | `sampling/`, `layers/sampler.py`, `constrained/` |
| 09 | Speculative decoding | `speculative/`, EAGLE, MTP, ngram, DFlash, verify and accept |
| 10 | PD disaggregation | `disaggregation/`, `connector/`, transfer backends |
| 11 | Parallelism and EPLB | `distributed/`, `eplb/`, `elastic_ep/` |
| 12 | Multimodal and LoRA | `multimodal/`, `lora/` |
| 13 | Structured output and reasoning parsers | `function_call/`, `parser/`, tool and reasoning formats |
| 14 | Observability and configuration | `observability/`, `server_args.py`, `arg_groups/`, `environ.py` |
| 15 | Source tree | every important folder, with pointers back here |

## Facts older posts get wrong

- **"RadixAttention is a plain radix tree."** The tree at this commit is page-aware: `RadixKey.page_aligned(page_size)` rounds matches to whole pages, and nodes can be bigram views for EAGLE. Eviction is pluggable (`eviction_policy`), and the tree can sit on top of a multi-tier HiCache that spills to host memory and disk. See §04.
- **"SGLang schedules whole prompts."** Chunked prefill splits a prompt across steps, and `ForwardMode.MIXED` carries decode rows beside a prefill chunk. Under DP attention a decode batch can even be converted to an extend batch. See §03.
- **"Prefill and decode run in the same process."** Under PD disaggregation they run in separate scheduler groups, and KV moves between them over a transfer backend. See §10.
- **"Retraction throws the work away."** A retracted request can be backed up to host memory, or rebootstrap under PD, instead of being recomputed from zero. See §03.
- **"CUDA graphs are decode-only."** There is a decode graph runner and a piecewise prefill graph runner (`prefill_cuda_graph_runner.py`). See §05.
- **"Grammar decoding is a post-processing filter."** A grammar mask is a stage inside `SamplingPipeline`, between the penalty and the logit bias, and grammars are compiled asynchronously by `GrammarManager` before a request is admitted. See §08, §13.
- **"The scheduler is one giant object."** `Scheduler` is assembled from mixins and around 40 component classes in `scheduler_components/` and `schedule_policies/`. See §03.

## Glossary

| Term | Meaning |
| - | - |
| **Prefill / extend** | One forward over many new prompt tokens. `ForwardMode.EXTEND`. |
| **Decode** | One forward that adds one token per running request. `ForwardMode.DECODE`. |
| **KV cache** | Stored keys and values of past tokens, so attention does not recompute them. |
| **Radix tree** | A tree where each edge holds a token segment and shared prefixes share one path. |
| **Prefix cache hit** | Tokens whose KV was found in the tree instead of being computed. |
| **Retraction** | Dropping a running request under memory pressure and requeueing it. |
| **Chunked prefill** | Splitting a long prompt into several prefill steps. |
| **Overlap** | Running scheduler CPU work for step N+1 while the GPU runs step N. |
| **DP attention** | Each attention-DP rank runs its own attention on its own requests; MoE work is gathered across ranks. |
| **PD disaggregation** | Prefill servers and decode servers run separately and pass KV. |
| **EPLB** | Expert-parallel load balancing: move experts between ranks. |
| **CUDA graph** | A recorded GPU launch sequence, replayed with one call to cut launch overhead. |
| **HiCache** | A hierarchy: GPU KV (L1), host memory (L2), storage such as files or NIXL (L3). |
| **Grammar** | A JSON schema, regex, EBNF or structural tag that masks invalid tokens. |
