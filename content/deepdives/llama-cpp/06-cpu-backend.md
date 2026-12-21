# 06. The CPU backend

The CPU backend is the part of ggml that runs a graph on the main processor.
It lives in `ggml/src/ggml-cpu/`.
This section follows that folder at commit `6a72ead`.
It covers 73 files and about 100567 lines.
The folder is large, so this section groups the files by job.

## In one picture

The CPU backend plugs into the ggml backend API.
It owns a device, a buffer type and a thread pool.
It turns one graph into per-node tasks.
Each task runs a kernel from `ops.cpp`, `quants.c`, `vec.cpp` or an accelerator file.

```mermaid
flowchart TB
  A["llama.cpp and ggml API"]
  B["ggml_backend_cpu_reg"]
  C["ggml_backend_cpu_device"]
  D["CPU buffer type"]
  E["ggml_graph_plan"]
  F["ggml_threadpool"]
  G["ggml_compute_forward"]
  H["ops.cpp"]
  I["quants.c"]
  J["vec.cpp"]
  K["repack.cpp"]
  L["tiled, AMX, KleidiAI, llamafile"]
  M["SSE, AVX, AVX512"]
  N["NEON, SVE, SME"]
  O["RVV, VXE, PowerPC"]
  A --> B
  B --> C
  C --> D
  C --> E
  E --> F
  F --> G
  G --> H
  G --> I
  G --> J
  G --> K
  G --> L
  I --> M
  I --> N
  I --> O
```

## What this part does

The CPU backend does five jobs.

1. **It registers a backend.** `ggml_backend_cpu_reg()` in `ggml-cpu.cpp` returns a registry with one device and a list of buffer types. The registry is what the ggml loader sees.
2. **It owns memory.** `ggml_backend_cpu_buffer_type()` gives the normal host buffer. Extra buffer types (repack, HBM) come from `ggml_backend_cpu_get_extra_buffer_types()`.
3. **It plans a graph.** `ggml_graph_plan()` in `ggml-cpu.c` walks every node. It asks `ggml_get_n_tasks()` how many threads the node can use. It also sizes the shared work buffer.
4. **It runs a graph.** `ggml_graph_compute()` starts the worker threads. Each thread walks the nodes. For each node it calls `ggml_compute_forward()`.
5. **It provides the kernels.** `ops.cpp` holds the tensor operations. `quants.c` and `arch/*/quants.c` hold the quantized dot products. `vec.cpp` holds the float helpers. `repack.cpp`, `tiled/`, `amx/`, `kleidiai/`, `llamafile/` and `spacemit/` hold faster paths.

The CPU backend is also the reference.
When another backend cannot run an op, the scheduler can put it on the CPU.

## File map

The table lists the main files by job. Line counts are from `wc -l` at the commit.

| Area | Files | What it does |
| --- | --- | --- |
| Backend object | `ggml-cpu.cpp`, `ggml-cpu.h` | Register the backend, device, buffer types, thread pool setters. |
| Graph engine | `ggml-cpu.c` | Plan, task counts, thread pool, barrier, dispatch switch, NUMA. |
| Ops | `ops.cpp`, `ops.h` | Tensor kernels: dup, add, mul_mat, soft_max, flash attention, rope, and many more. |
| Elementwise helpers | `binary-ops.cpp`, `binary-ops.h`, `unary-ops.cpp`, `unary-ops.h` | Template helpers for binary and unary ops. |
| Float vectors | `vec.cpp`, `vec.h` | `ggml_vec_*` helpers and conversions. |
| Quantized dot products | `quants.c`, `quants.h` | Generic fallback kernels. |
| Native quant kernels | `arch/x86/quants.c`, `arch/arm/quants.c`, `arch/powerpc/quants.c`, `arch/s390x/quants.c`, `arch/riscv/quants.c`, `arch/loongarch/quants.c` | Per-architecture optimized kernels. |
| Fallback naming | `arch-fallback.h` | Maps `*_generic` names to plain names when no native kernel exists. |
| SIMD macros | `simd-mappings.h` | Chooses the vector macro set at compile time. |
| Feature probes | `arch/x86/cpu-feats.cpp`, `arch/arm/cpu-feats.cpp` | Runtime CPUID and `hwcaps` scoring for dynamically loaded variants. |
| Type traits | `traits.cpp`, `traits.h` | Extra buffer type hooks: extra compute, extra work size. |
| Repacking | `repack.cpp`, `repack.h` | Convert weights to a friendly layout at load time. |
| Tiled matmul | `tiled/tiled.cpp`, `tiled/tiled.h`, `tiled/tiled-kernel.h` | Tile K-quant matmul when it pays off. |
| AMX | `amx/amx.cpp`, `amx/amx.h` | Intel AMX matrix path. |
| KleidiAI | `kleidiai/kleidiai.cpp`, `kleidiai/kleidiai.h` | Arm KleidiAI micro-kernels. |
| llamafile | `llamafile/sgemm.cpp`, `llamafile/sgemm.h` | TinyBLAS F32 GEMM. |
| SpacemiT | `spacemit/ime.cpp`, `spacemit/ime_env.cpp`, `spacemit/*.h` | RISC-V IME path. |
| HBM | `hbm.cpp`, `hbm.h` | High-bandwidth memory buffer via memkind. |
| Build | `CMakeLists.txt` | Sources per arch, build variants, feature flags, KleidiAI fetch. |

Two headers outside the folder matter.
`ggml/include/ggml-cpu.h` declares `ggml_type_traits_cpu` and the public CPU API.
`ggml/src/ggml-backend.cpp` defines the plain CPU buffer type at line 3198.

## How it works, step by step

This part follows one graph from the scheduler to a kernel.

```mermaid
flowchart TB
  A["ggml_backend_cpu_graph_compute"] --> B["ggml_graph_plan"]
  B --> C["ggml_get_n_tasks per node"]
  C --> D["size the work buffer"]
  D --> E["cplan.n_threads = min max_tasks, n_threads"]
  E --> F["ggml_graph_compute"]
  F --> G["kick off worker threads"]
  G --> H["ggml_graph_compute_thread"]
  H --> I["for each node"]
  I --> J["ggml_compute_forward"]
  J --> K{"op type"}
  K --> L["mul_mat"]
  K --> M["flash_attn_ext"]
  K --> N["mul_mat_id"]
  K --> O["other ops"]
  L --> P["thread pool chunk counter"]
  M --> P
  N --> P
  P --> Q["ggml_barrier between nodes"]
  Q --> I
```

### 1. Registration, buffers and thread pools

`ggml-cpu.cpp` builds the backend object.

- `ggml_backend_cpu_reg()` returns a static registry. The registry holds one `ggml_backend_cpu_device` and the buffer type list.
- `ggml_backend_cpu_device` describes the device: its name, its memory query and its capability list. `ggml_backend_cpu_device_get_memory()` reports free memory equal to total memory, because the host has no fixed VRAM limit (not a runtime probe).
- `ggml_backend_cpu_init()` creates a backend from the device. The backend's `graph_compute` function is `ggml_backend_cpu_graph_compute()`.
- `ggml_backend_cpu_buffer_type()` itself is in `ggml-backend.cpp`. The CPU folder only exposes and wraps it.
- `ggml_backend_cpu_get_extra_buffer_types()` returns additional buffer types. These include the repack buffer from `repack.cpp` and the HBM buffer from `hbm.cpp` when `GGML_USE_CPU_HBM` is defined.
- Thread pool setters (`ggml_backend_cpu_set_n_threads`, `ggml_backend_cpu_set_threadpool`, `ggml_backend_cpu_set_abort_callback`) let llama.cpp control the pool from outside.

A thread pool is a set of worker threads that stay alive between graphs.
`struct ggml_threadpool` is defined at `ggml-cpu.c:496`.
It holds a mutex, a condition variable, the current graph and plan, a barrier counter, a chunk counter and an array of workers.
`ggml_threadpool_params_init()` in `ggml.c` sets the defaults: priority 0, poll 50, no strict CPU pinning, no mask.
`GGML_DEFAULT_N_THREADS` is 4 and `GGML_MAX_N_THREADS` is 512 (`ggml/include/ggml.h`).

### 2. Task counts and the plan

`ggml_graph_plan()` walks the graph once, before any thread starts.

For each node it calls `ggml_get_n_tasks(tensor, n_threads)`.
That function decides how many ways the op can be split.
It is op-specific. For example, a `mul_mat` can use one thread per output chunk, and many elementwise ops can use one thread per row block.
The plan keeps the maximum task count over all nodes.
The final thread count is `MIN(max_tasks, n_threads)`.

The plan also sizes the shared work buffer.
`mul_mat` needs space for the quantized copy of the right-hand matrix, so the size depends on the node shapes and types.
The total is padded by a cache line per thread so that each thread's scratch area starts aligned.

### 3. Dispatch

The dispatch switch is `ggml_compute_forward()` in `ggml-cpu.c` (around line 1934).
It contains 102 `case GGML_OP_*` entries from about line 1951 to line 2371.
Each case calls a `ggml_compute_forward_*` function.

`ops.cpp` defines 89 `ggml_compute_forward_*` functions. `ops.h` declares them.
Some cases are handled elsewhere or inline, which is why the counts differ.
So the brief's idea that the table lives in `ops.cpp` is not exact: `ops.cpp` has the kernels, and `ggml-cpu.c` has the switch.

Before the switch, the engine handles a few general things: contiguity checks, the abort callback, and the optional op fusion pass.
Fusion joins small ops into one pass when `GGML_CPU_DISABLE_FUSION` is not set.

### 4. The thread loop and the barrier

Each worker runs `ggml_graph_compute_thread()`.
It loops over the nodes in order.
For node `i`, thread `t` gets a `ggml_compute_params` with `ith = t` and `nth = number of active threads`.
The kernel reads those fields and splits its work.

Between nodes the threads meet at `ggml_barrier()` (`ggml-cpu.c:591`).
The barrier is an atomic spin on a counter, with a short pause between reads.
A thread that is not needed for a node still waits at the next barrier, so all threads stay in step.

The worker wait loop is hybrid.
It spins for `1024*128*poll` rounds of `ggml_thread_cpu_relax()` and then blocks on the condition variable.
The `poll` value comes from the thread pool parameters.

### 5. The quantized dot product

Most CPU time in an LLM goes to `mul_mat` with quantized weights.
A quantized tensor stores groups of values in blocks.
Each block has a scale and packed bits.

For Q4_0 (`ggml-common.h:212`):

```c
#define QK4_0 32
typedef struct {
    ggml_half d;           // scale
    uint8_t   qs[QK4_0/2];  // 32 nibbles
} block_q4_0;
```

So one block holds 32 weights in 18 bytes.
Q8_0 has a float16 scale and 32 int8 values.
K-quants use 256-value super-blocks (`QK_K`), for example `block_q4_K` and `block_q8_K`.

`mul_mat` does three things:

1. **Pick the kernel.** `type_traits_cpu[src0->type]` gives `vec_dot`, `vec_dot_type` and `from_float`.
2. **Quantize the activations.** The right-hand matrix `src1` is converted to `vec_dot_type` (usually Q8_0 or Q8_K) with `from_float`, into the shared work buffer.
3. **Dot.** For each output element the kernel calls `vec_dot(n, &sum, ..., row_a, ..., row_b, ...)`.

A `vec_dot` implementation loads one block from each side, converts the packed values, multiplies, and adds to an accumulator.
The per-type function is chosen at link or compile time.
`quants.c` has the generic versions, named `*_generic`.
`arch/x86/quants.c` has the native versions, for example `ggml_vec_dot_q4_0_q8_0` at line 783 and `ggml_vec_dot_q4_K_q8_K` at line 2167.
`arch-fallback.h` renames a `*_generic` function to the plain name when the architecture has no native one (`quants.c:10`).

### 6. SIMD selection

There are two moments of selection: build time and run time.

**Build time.** `simd-mappings.h` checks compiler macros and defines one macro family.
The file has branches for SVE (line 204), NEON (363), AVX512 (478), AVX (613), SSE3 (932), VXE (1201) and RVV (1322).
For example, with `__AVX2__` the macros map `ggml_vec_fma_ps` and friends to `_mm256_*` intrinsics.
The source files then use only the `ggml_*` macro names.
This is why one `quants.c` can compile for many ISAs.

**Run time.** The CPU has to match the binary to the machine.
`ggml_cpu_has_avx()` and its 25 siblings in `ggml-cpu.c` (from line 3844) are compile-time checks such as `#if defined(__AVX2__)`. They report what the binary was built for, not what the CPU supports.
Real run-time detection is in `arch/x86/cpu-feats.cpp` (CPUID) and `arch/arm/cpu-feats.cpp` (Linux `hwcaps` through `ggml_feats_get_arch64_runtime()`).
These files define `ggml_backend_score()` through `GGML_BACKEND_DL_SCORE_IMPL`.
When the build has several CPU variants and loads them dynamically (`GGML_BACKEND_DL` + `GGML_CPU_ALL_VARIANTS`), the loader picks the variant with the highest score that the machine can run.
The x86 score checks each feature bit. The Arm score returns 0 if a required feature is missing, else adds a bit per feature.

### 7. Repacking and accelerator paths

Repacking changes the memory layout of weights at load time so the inner loop reads them in order.

- The repack buffer type is a wrapper around a host buffer (`repack.cpp`).
- `ggml_repack_get_optimal_repack_type()` picks a `tensor_traits<block, INTER_SIZE, NB_COLS, PARAM_TYPE>` from the tensor type and the available features. For example, Q4_0 on AVX2 uses an 8x8 interleave, and NEON with dot-product uses 4x4.
- When the model loads, `set_tensor` repacks each tensor.
- At compute time, the repack path runs `gemv` for one row and `gemm` for many rows.
- The repack path is reached through `ggml_cpu_extra_compute_forward()` in `traits.cpp`, not through the main switch.

The accelerator files add more paths:

- **AMX** (`amx/amx.cpp`) is built only when both `__AMX_INT8__` and `__AVX512VNNI__` are set. It uses Intel's matrix tiles.
- **KleidiAI** (`kleidiai/kleidiai.cpp`) is AArch64-only and off by default (`GGML_CPU_KLEIDIAI`). The build fetches KleidiAI `v1.32.0`. It selects micro-kernels by CPU features.
- **llamafile** (`llamafile/sgemm.cpp`) is TinyBLAS. It handles F32 GEMM, mostly for prompt processing (many rows), and falls back otherwise.
- **Tiled** (`tiled/tiled.cpp`) unpacks K-quant tiles and multiplies them in a cache-friendly shape. It is on by default, but only for AVX/AVX2/AVX512VNNI builds, F32 output, K-quant or IQ weights, and enough rows. `GGML_CPU_TILED_MM` turns it off and `GGML_CPU_TILED_MM_FORCE` forces it for tests.
- **SpacemiT IME** (`spacemit/ime.cpp`) is a RISC-V path with its own environment variables.

### 8. Thread scheduling for matmul, attention and MoE

`mul_mat` splits the output matrix into chunks.
The chunk size is 16 rows, or 64 when one side has a single row, and 1024 on s390x.
If the number of chunks is small compared with the thread count, or the machine is NUMA, the chunks are split again by thread.
Threads take work with an atomic increment on `threadpool->current_chunk`, so a slow thread does not hold up the others.
Inside a chunk, the kernel works on 16x16 blocks and keeps a `float tmp[32]` accumulator.
It calls `vec_dot` once per block row, with `nrc` rows at a time when the type supports it. `nrows` is 2 only when `__ARM_FEATURE_MATMUL_INT8` is set.

Flash attention (`ggml_compute_forward_flash_attn_ext`, `ops.cpp:9719`) splits the query rows into chunks of 64 (`GGML_FA_TILE_Q`) and walks key/value in tiles of 64 (`GGML_FA_TILE_KV`, both in `common.h`).
Threads also pull chunks with `ggml_threadpool_chunk_add()` (line 9714).
When there is one query head, one batch, and a long key sequence, the code can split the key/value range across threads and then reduce partial results with `ggml_flash_attn_ext_reduce_partials`.

MoE uses `mul_mat_id`.
The expert weights are stacked in `src0`, and an `ids` tensor says which expert each token uses.
The kernel builds a row map (`mmid_row_mapping`, `MMID_MATRIX_ROW`) from `(token, expert slot)` to a matrix row.
Tasks are split over the expert slices and the token rows.
Each task runs the same `vec_dot` loop as `mul_mat`, on the selected expert rows only.
This balances work because each token touches only a few experts.

## Key data structures

### `ggml_compute_params` (`ggml-cpu-impl.h:18`)

| Field | Type | Meaning |
| --- | --- | --- |
| `ith` | `int` | Thread index, from 0. |
| `nth` | `int` | Number of active threads for this node. |
| `wsize` | `size_t` | Size of the shared work buffer. |
| `wdata` | `void *` | Shared work buffer, used for quantized activations and row maps. |
| `threadpool` | `ggml_threadpool *` | The pool that owns the chunk counter. |
| `use_ref` | `bool` | Ask for the reference implementation. |

### `ggml_type_traits_cpu` (`ggml/include/ggml-cpu.h:117`)

| Field | Type | Meaning |
| --- | --- | --- |
| `from_float` | function pointer | Convert F32 to the dot-product type. |
| `vec_dot` | function pointer | Dot product of one weight row and one activation row. |
| `vec_dot_type` | `ggml_type` | Type the activations are converted to. |
| `nrows` | `int64_t` | Rows processed at once by `vec_dot`. |

### `ggml_threadpool` (`ggml-cpu.c:496`)

| Field | Meaning |
| --- | --- |
| `mutex`, `cond` | Lock and condition for the worker wait. |
| `cgraph`, `cplan` | Graph and plan being run. |
| `n_graph` | Graph count in the high bits, active thread count in the low 16 bits. |
| `n_barrier`, `n_barrier_passed` | Barrier generation and arrival counters. |
| `current_chunk` | Atomic chunk counter for dynamic work stealing. |
| `stop`, `pause`, `abort` | Control flags. |
| `workers`, `n_threads` | Worker array and thread count. |
| `prio`, `poll`, `ec` | Priority, spin count, and error code. |

### Quantized blocks

| Type | Block size | Layout | Bytes per block |
| --- | --- | --- | --- |
| `block_q4_0` | 32 | `ggml_half d`, 16 packed nibble bytes | 18 |
| `block_q8_0` | 32 | `ggml_half d`, 32 int8 values | 34 |
| `block_q4_K` | 256 | super-block scale/min plus 4-bit quants | (see `ggml-common.h:369`) |
| `block_q8_K` | 256 | super-block scale plus int8 quants | (see `ggml-common.h:411`) |

## Pseudocode

The blocks are simplified C++ that keep the real control flow.

### Plan and run

```cpp
// ggml-cpu.c, simplified
int max_tasks = 1;
for (tensor in graph) {
    int t = ggml_get_n_tasks(tensor, n_threads);
    max_tasks = max(max_tasks, t);
    work_size += work_size_for(tensor);
}
plan.n_threads = min(max_tasks, n_threads);
work_size += CACHE_LINE_SIZE * n_threads;   // alignment padding

threadpool.n_threads = plan.n_threads;
for (worker in threadpool.workers)
    start(worker, ggml_graph_compute_thread);

// each thread:
void ggml_graph_compute_thread(threadpool, ith, nth) {
    for (node in graph) {
        params.ith = ith;
        params.nth = active_threads(node);
        ggml_compute_forward(&params, node);
        ggml_barrier(threadpool);   // all threads meet here
    }
}
```

### Chunked matmul

```cpp
// ggml-cpu.c, ggml_compute_forward_mul_mat, simplified
int chunk_size = (nr0 == 1 || nr1 == 1) ? 64 : 16;
int nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
int nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

if (nchunk0 * nchunk1 < nth * 4 || numa) {
    // split each chunk by thread as well
}

int chunk = ith;
while (chunk < nchunk0 * nchunk1) {
    int ir0 = (chunk / nchunk1) * chunk_size;
    int ir1 = (chunk % nchunk1) * chunk_size;

    for (i1 = ir1; i1 < min(ir1 + chunk_size, nr1); i1++) {
        for (i0 = ir0; i0 < min(ir0 + chunk_size, nr0); i0++) {
            float tmp[32] = {0};
            for (block = 0; block < nb; block++) {
                vec_dot(block_len, tmp, ...,
                        src0_row + block, src1_q8 + block);
            }
            sum[i1 * nr0 + i0] = rows_sum(tmp);
        }
    }
    chunk = atomic_fetch_add(&threadpool->current_chunk, 1);
}
```

### Quantized dot product

```cpp
// arch/x86/quants.c, ggml_vec_dot_q4_0_q8_0, simplified
void ggml_vec_dot_q4_0_q8_0(int n, float * s, ...,
                           const void * vx, const void * vy, ...) {
    const block_q4_0 * x = vx;
    const block_q8_0 * y = vy;
    int nb = n / QK4_0;          // 32 values per block
    float sumf = 0;

    for (int ib = 0; ib < nb; ib++) {
        // 1. load the nibbles and expand to int8
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        qx = _mm256_sub_epi8(qx, offset_8);   // range now -8..7

        // 2. load the int8 activations
        __m256i qy = _mm256_loadu_si256((const __m256i *) y[ib].qs);

        // 3. integer multiply-add of 4 bytes into 1 int16 pair
        __m256i q = _mm256_maddubs_epi16(qx, qy);
        q = _mm256_madd_epi16(q, _mm256_set1_epi16(1));  // pairs to int32

        // 4. apply the scale of both blocks
        __m256 d = _mm256_set1_ps(f16(x[ib].d) * f16(y[ib].d));
        __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(q), d);
        sumf += horizontal_sum(acc);
    }
    *s = sumf;
}
```

The pattern is the same for every type: **load the packed block, unpack it, do integer multiply-add, then apply the block scales.**
The K-quant versions add a second step for the min values and the super-block scale.

## Knobs

### Runtime

| Knob | Where | Effect |
| --- | --- | --- |
| `n_threads` | `llama.cpp` / backend setter | Maximum worker threads. Capped by `GGML_MAX_N_THREADS` (512). |
| `cpumask` | thread pool params | Which CPUs threads may use. All zero means inherit. |
| `strict_cpu` | thread pool params | Pin each thread to one CPU instead of sharing a mask. |
| `prio` | thread pool params | Thread priority. Default 0. |
| `poll` | thread pool params | Spin rounds before sleeping. Default 50. |
| `GGML_CPU_DISABLE_FUSION` | `ggml_cpu_init` (`ggml-cpu.c:4138`) | Turn off op fusion. |
| `GGML_CPU_TILED_MM` | `tiled/tiled.cpp:577` | Master switch for tiled matmul. On by default. |
| `GGML_CPU_TILED_MM_FORCE` | `tiled/tiled.cpp:588` | Force the tiled path even when unprofitable. Test only. |
| `GGML_KLEIDIAI_SME` | `kleidiai/kleidiai.cpp:314` | Let KleidiAI use SME. |
| `GGML_TOTAL_THREADS` | `kleidiai/kleidiai.cpp:315` | Thread count for KleidiAI. |
| `GGML_KLEIDIAI_CHUNK_MULTIPLIER` | `kleidiai/kleidiai.cpp` | Chunk size multiplier for KleidiAI. |
| `KMP_BLOCKTIME` | `ggml_cpu_init` (`ggml-cpu.c:4117`) | Set only if unset. Keeps Intel OpenMP workers spinning. |
| `SPACEMIT_*` | `spacemit/ime_env.cpp` | Core choice, memory backend, TCM switch. |

### Build

| Option | Default | Effect |
| --- | --- | --- |
| `GGML_NATIVE` | ON unless cross-compiling | Tune for the build machine (`-march=native`). |
| `GGML_OPENMP` | ON | Use OpenMP where the code asks for it. |
| `GGML_CPU_REPACK` | ON | Runtime weight repacking (for example Q4_0 to a friendlier layout). |
| `GGML_CPU_KLEIDIAI` | OFF | Build the KleidiAI kernels (AArch64). |
| `GGML_LLAMAFILE` | ON in llama.cpp | Build TinyBLAS. |
| `GGML_CPU_HBM` | OFF | Use memkind for high-bandwidth memory. |
| `GGML_CPU_ALL_VARIANTS` | OFF | Build many CPU variants for dynamic loading. Needs `GGML_BACKEND_DL`. |
| `GGML_BACKEND_DL` | OFF | Load backends as shared objects and score them at run time. |

A useful rule: `GGML_NATIVE=ON` is fastest for your own machine, and `GGML_CPU_ALL_VARIANTS=ON` plus `GGML_BACKEND_DL=ON` is best when one binary must run on many machines.

## How it connects

- **Up to ggml core.** The CPU backend implements the `ggml_backend` interface from `ggml-backend-impl.h`. The scheduler, the buffer allocator and the graph runner call into it through that interface.
- **Up to llama.cpp.** llama.cpp sets the thread count and thread pool on the CPU backend. It also asks the backend's device for memory and capability information. Model weights that do not fit on a GPU, or ops a GPU cannot run, land here.
- **Sideways to other backends.** The CPU backend is the fallback and the reference. Its kernels are also the correctness baseline for the GPU backends.
- **Down to the kernels.** Everything above the switch is shared. Everything below is per-op and per-ISA, which is why the folder has many `arch/*` files and several accelerator subfolders.
- **To the rest of the guide.** The quantization formats used here are described in the quantization section. The build system that selects these flags is described in the build section.

## Not confirmed

The following points were not fully verified line by line, or rest on a reading of the code rather than a run:

- The exact per-type `tensor_traits` parameters in `repack.cpp` (interleave size and column count for every quant type). I read Q4_0 examples but not the full table.
- The exact minimum number of rows before tiled matmul is used. `ggml_tiled_supported()` in `tiled/tiled.cpp` checks the shape, but I did not confirm the final threshold constant.
- How much the OpenMP path is used at run time when `GGML_OPENMP` is ON and the internal thread pool is also active. Both exist in the code.
- The precise semantics of `GGML_KLEIDIAI_CHUNK_MULTIPLIER` and `GGML_TOTAL_THREADS` inside KleidiAI.
- The AMX tile configuration and the exact ops it handles. I read only the top of `amx/amx.cpp`.
- The SpacemiT IME path. It is RISC-V-specific and I read only its includes and environment parsing.
- The exact list of `GGML_OP_*` cases that bypass `ops.cpp` in the dispatch switch.
- Any performance number. This section describes the code, and all claims about speed are qualitative.
