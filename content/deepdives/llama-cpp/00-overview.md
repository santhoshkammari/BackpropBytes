# llama.cpp, the whole system: a deep dive from the code

> Source: llama.cpp `master` at commit 6a72ead (`6a72ead8115d17ffe8d37bd32d49cd1135548f96`, 20 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the llama.cpp repo and pinned one commit.
2. We measured every folder: `src/` has 267 source files and 137,556 lines, `ggml/` has 1,076 files and 536,316 lines, and `tools/` has 229 files and 122,779 lines.
3. We cut the code into 14 subsystems, from the build and the CLI to the server.
4. One writer agent took each subsystem. It read the code in depth and wrote one section.
5. A 15th writer built the full source tree.
6. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What llama.cpp is, in one line

llama.cpp is a C and C++ inference engine for large language models. It runs on CPUs and on many kinds of GPUs, it reads models in the GGUF format, and it computes on its own tensor library, ggml.

## The 6 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **One file format, mapped not copied** | A model is one GGUF file: metadata, a tensor table, then the weights. The loader can `mmap` the file, so a tensor points into the file pages instead of being copied. | §02, §03 |
| **One engine for every model family** | The GGUF file names its architecture. A table maps that name to a C++ model class in `src/models/`. All classes share one graph-building base, `llm_graph_context`. | §04 |
| **Everything goes through ggml** | llama.cpp never calls a kernel directly. It adds ops to a `ggml_cgraph`. The ggml scheduler splits that graph across the CPU and GPU backends and the allocator places the tensors. | §05 |
| **Weights are blocks of integers** | Quantized tensors store blocks of weights with a scale. K-quants and I-quants use a 256-element super-block. The backend kernels decode the block and multiply it without a full dequantize step. | §12, §06, §07 |
| **The KV cache is a module, not a buffer** | Attention memory is one implementation of `llama_memory_i`. Full attention, sliding window, recurrent state, hybrid and MLA/indexer variants all plug in behind that interface. | §08 |
| **The sampler is a chain, and it can run on the GPU** | Sampling is an ordered chain of small samplers. A grammar is a separate pushdown machine that masks tokens. Some chains can be compiled into the ggml graph and run on the backend. | §09 |

One more change is easy to miss. At this commit `llama-cli` is not a plain terminal REPL. It is a chat client that speaks HTTP to a `llama-server`, and it starts that server in a background thread when no server address is given (§01, §11).

## The whole system in one picture

```mermaid
flowchart TD
    U1["User: llama-cli chat"] --> CL["tools/cli: HTTP client"]
    U2["User: HTTP client"] --> HT["server-http: cpp-httplib"]
    CL --> HT
    HT --> RT["server routes: server-context"]
    RT --> Q["server_queue: tasks"]
    Q --> LOOP["server main loop"]
    LOOP --> SLOT["slots: one per parallel request"]
    SLOT --> CHAT["common/chat: template and PEG parser"]
    CHAT --> TOK["llama-vocab: tokenize"]
    TOK --> BATCH["llama_batch: tokens, positions, seq ids"]
    BATCH --> CTX["llama_context: llama_decode"]
    CTX --> MEM["memory module: KV cache cells"]
    CTX --> GRAPH["llm_graph_context: build graph"]
    GRAPH --> GGML["ggml_cgraph"]
    GGML --> SCHED["ggml_backend_sched"]
    SCHED --> CPU["CPU backend"]
    SCHED --> GPU["CUDA, Metal, Vulkan, SYCL"]
    CTX --> LOGITS["logits"]
    LOGITS --> SAMP["common_sampler: grammar and chain"]
    SAMP --> DETOK["detokenize"]
    DETOK --> RESP["SSE or JSON response"]
    RESP --> HT
```

**How to read it.** A request enters over HTTP (or from the CLI client). The server turns it into a task and a slot. The slot renders the chat template, tokenizes, and fills a batch. `llama_decode` finds KV cells, builds a graph, and lets ggml compute it on whatever backend holds each node. The logits go to the sampler chain, the chosen token goes back into the text, and the text streams to the client. The loop repeats once per generated token.

## The life of one request

1. **Start.** `llama-server` parses its flags in `tools/server/main.cpp`, builds a `server_context_impl`, and loads the model through `common_init_from_params` (§01, §11).
2. **Arrive.** cpp-httplib accepts the connection in `server-http.cpp`. Middleware checks the API key and the server state. The route lambda registered by `server_register_routes()` runs (§11).
3. **Queue.** The handler builds a `server_task` (prompt, sampling params, response channel) and pushes it to `server_queue`. The main loop pops it and gives it a free slot (§11).
4. **Prepare.** `server-chat` applies the Jinja chat template (`common_chat_templates_apply`) and tokenizes the prompt (`common_tokenize`). The slot writes a `llama_batch` with tokens, positions and sequence ids (§10, §08).
5. **Decode.** `llama_decode` updates the memory module, splits the batch into ubatches, and for each one calls `process_ubatch` → `model.build_graph(gparams)` → `ggml_backend_sched_alloc_graph` → `graph_compute` (§08, §04, §05).
6. **Compute.** ggml runs each node on the backend that owns it: CPU kernels from `ggml-cpu`, or GPU kernels from CUDA, Metal, Vulkan or SYCL (§06, §07).
7. **Sample.** The logits of the last token go through the grammar mask and the sampler chain (`common_sampler_sample`). The chosen token is accepted by the grammar and appended to the slot (§09).
8. **Reply.** The token is turned back into text with the vocab. The server pushes it to the response queue and the HTTP thread writes an SSE chunk or a JSON field (§10, §11).
9. **Repeat.** The next batch holds one token. Steps 5 to 8 run again until an end-of-generation token or a stop condition. Then the slot is free.

## One decode step, as pseudocode

This is simplified. It follows `llama_decode` in `src/llama-context.cpp` (around line 5556) and `llama_context::process_ubatch` (line 2122).

```cpp
// one llama_decode call = one step of the main loop
int32_t llama_decode(llama_context * ctx, llama_batch batch) {
    llama_batch_allocr balloc(ctx->cparams.batch);      // token, pos, seq bookkeeping
    balloc.init(batch);

    ctx->memory_update(false);                          // layer input reuse, nextn
    auto * mctx = ctx->memory->init_batch(balloc,       // memory module plans cells
                                         n_ubatch, embd_all);
    for (int i = 0; i < n_ubatch; i++) {
        const llama_ubatch & ub = mctx->get_ubatch();    // one small batch
        if (!mctx->apply()) return -1;                   // write cells, masks

        auto * res = ctx->process_ubatch(ub, gtype, mctx, status);
        //  process_ubatch:
        //    gparams = graph_params(res, ub, mctx, gtype);
        //    gf = model.build_graph(gparams);             // llm_graph_context
        //    ggml_backend_sched_alloc_graph(sched, gf);
        //    res->set_inputs(&ub);
        //    graph_compute(gf, ub.n_tokens > 1);          // ggml computes

        ctx->extract_logits(res, ub);                    // copy logits to the host
        ctx->extract_embeddings(res, ub);
        mctx->next();                                   // next ubatch
    }
    return 0;
}

// the caller side, once per generated token
while (!done) {
    llama_decode(ctx, batch);                           // one token per sequence
    common_sampler_sample(smpl, ctx, -1);                // grammar + chain
    common_sampler_accept(smpl, id, true);
    batch = llama_batch_get_one(&id, 1);                 // next input
}
```

## Where each part lives

| § | Section | Files it covers |
| - | - | - |
| 01 | Entrypoints, build system and the CLI | `CMakeLists.txt`, `include/llama.h`, `src/llama.cpp`, `common/arg.*`, `common/common.*`, `tools/cli/`, `app/` |
| 02 | The GGUF file format | `ggml/include/gguf.h`, `ggml/src/gguf.cpp`, `gguf-py/`, `tools/gguf-split/` |
| 03 | Model loading, memory mapping and saving | `src/llama-model-loader.*`, `src/llama-mmap.*`, `src/llama-model-saver.*` |
| 04 | Model architectures and graph building | `src/models/` (198 files), `src/llama-arch.*`, `src/llama-graph.*`, `src/llama-hparams.*` |
| 05 | ggml core: tensors, graphs, allocator and backend interface | `ggml/src/ggml.c`, `ggml-alloc.c`, `ggml-backend*.cpp`, `ggml-quants.c` |
| 06 | The CPU backend and quantized kernels | `ggml/src/ggml-cpu/` (73 files) |
| 07 | GPU backends: CUDA, Metal, Vulkan, SYCL and friends | `ggml/src/ggml-cuda/`, `ggml-metal/`, `ggml-vulkan/`, `ggml-sycl/` |
| 08 | Context, memory modules and the KV cache | `src/llama-context.*`, `src/llama-kv-cache*`, `src/llama-memory*`, `src/llama-batch.*` |
| 09 | Sampling, logits filters and grammars | `src/llama-sampler.*`, `src/llama-grammar.*`, `common/sampling.*` |
| 10 | Vocabulary, tokenizer and chat templates | `src/llama-vocab.*`, `src/unicode.*`, `src/llama-chat.*`, `common/chat.*`, `common/jinja/` |
| 11 | The llama-server | `tools/server/` |
| 12 | Quantization: types, the quantizer and imatrix | `tools/quantize/`, `src/llama-quant.*`, `tools/imatrix/` |
| 13 | Model conversion and the gguf-py library | `convert_hf_to_gguf.py`, `conversion/` (142 files), `gguf-py/` |
| 14 | Multimodal, fine-tuning, adapters and the tool suite | `tools/mtmd/`, `tools/tuning/`, `tools/llama-bench/`, `common/speculative.*`, `src/llama-adapter.*` |
| 15 | The full llama.cpp source tree | one line per important folder and file |

## How the parts connect

The code has four layers, and each one only calls the layer below it.

- **ggml** (§05) is the bottom. It owns tensors, the graph, the scheduler, the allocator and the backend interface. The CPU backend (§06) and the GPU backends (§07) implement that interface. Quantized block formats (§12) are defined here too.
- **llama** (§03, §04, §08, §09, §10) sits on ggml. It loads a model, builds a graph per batch, owns the memory modules, and samples tokens. The public C API in `include/llama.h` is its boundary (§01).
- **common** (§01, §09, §10, §13, §14) wraps llama for tools: argument parsing, chat templates, sampler chains, GGUF helpers.
- **tools** (§11, §12, §14) are the programs: server, quantizer, imatrix, benchmark, multimodal, and the CLI.

A model file enters at the top left through conversion (§13), is made smaller by quantization (§12), is loaded by §03, is executed by §04 and §08 on ggml (§05 to §07), and is served by §11.

## Facts at this commit that older blog posts get wrong

- **"llama.cpp is a small C file."** At this commit `src/` alone is 267 files and 137k lines, and `ggml/` is 1,076 files and 536k lines. It is a large C++ project with a C API (§01, §05).
- **"The CLI is a terminal REPL."** `llama-cli` is a chat client over HTTP, with `llama-server` running in the same process by default (§01).
- **"GGUF is just a weights blob."** GGUF carries the tokenizer, hyperparameters and arbitrary metadata as typed key-value records, plus a tensor table. There is no checksum and no endianness flag; readers detect a swapped file themselves (§02).
- **"Weights are copied into memory."** The loader can mmap the file and point tensors at its pages. Copies happen only when a buffer type needs them (§03).
- **"llama.cpp supports a handful of models."** `llm_arch` has 192 values and `src/models/` has 198 files, all sharing one graph-building base (§04).
- **"The KV cache is one big buffer."** It is a family of memory modules: full attention, sliding-window attention, recurrent state, hybrid combinations, and MLA/indexer variants (§08).
- **"Sampling is top-k then top-p in C."** It is a configurable chain of samplers, and part of it can be compiled into the ggml graph and run on the GPU (§09).
- **"The server is a thin wrapper around llama_decode."** It has slots, a task queue, continuous batching, prompt caching, context shifting, router mode with child processes, MCP, and several API dialects (§11).
- **"Quantization is just Q4_0."** The code has legacy blocks, K-quants, I-quants, MXFP4 and ternary types, with per-tensor mixed quantization and importance-matrix weighting (§12).

## Words used in this guide

| Word | Meaning |
| - | - |
| **GGUF** | The model file format: header, typed metadata, tensor table, aligned tensor data. |
| **ggml** | The tensor library under llama.cpp: tensors, graphs, backends, allocator. |
| **tensor** | An n-dimensional array with a type, a shape and strides. A `ggml_tensor`. |
| **graph** | A `ggml_cgraph`: the ordered list of ops that produce one result. |
| **backend** | A driver for one compute device (CPU, CUDA GPU, Metal, Vulkan, RPC, ...). |
| **buffer / buffer type** | Memory on a device, and the allocator that makes it. |
| **ubatch** | A "micro batch": the part of a batch that one graph compute handles. |
| **KV cache** | The stored keys and values of past tokens, kept in cells. |
| **memory module** | The `llama_memory_i` implementation that owns past-token state (KV or recurrent). |
| **logits** | One score per vocabulary token, for the last position. |
| **sampler** | A small object that filters, scores or picks from the logits. |
| **grammar** | A GBNF or JSON-schema rule set that masks tokens that cannot extend a valid string. |
| **quantization** | Storing weights as blocks of small integers plus scales. |
| **mmap** | Mapping a file into memory so reads go straight to its pages. |
| **slot** | One request in progress inside the server, with its own context state. |
| **imatrix** | Importance matrix: per-channel weights from a calibration run, used by the quantizer. |
