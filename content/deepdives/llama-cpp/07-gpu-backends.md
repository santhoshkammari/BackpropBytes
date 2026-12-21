# 07. GPU backends: CUDA, Metal, Vulkan, SYCL and friends

> Scope: `ggml/src/ggml-cuda/`, `ggml/src/ggml-metal/`, `ggml/src/ggml-vulkan/`, `ggml/src/ggml-sycl/`, `ggml/src/ggml-hip/`, `ggml/src/ggml-blas/`, `ggml/src/ggml-rpc/`, `ggml/src/ggml-opencl/`, `ggml/src/ggml-cann/` and the other backend folders, plus their headers in `ggml/include/`. Source: llama.cpp commit 6a72ead.

## In one picture

ggml is a tensor library. The tensor library itself only knows about graphs of operations. A **backend** is a driver plugin. It can allocate memory, hold tensors and run graph nodes. GPU backends are backends that use a GPU. The same code shape is used for CUDA, Metal, Vulkan, SYCL, HIP, RPC, BLAS and the rest.

The picture has four levels. The registry lists backends. A backend lists devices. A device makes a compute backend and buffer types. A buffer type makes buffers, and buffers hold tensors.

```mermaid
flowchart TD
    A["ggml_backend_registry in ggml-backend-reg.cpp"] --> B["ggml_backend_reg: CUDA"]
    A --> C["ggml_backend_reg: Metal"]
    A --> D["ggml_backend_reg: Vulkan"]
    A --> E["ggml_backend_reg: CPU"]
    B --> B1["ggml_backend_device: CUDA0"]
    B1 --> B2["ggml_backend_buffer_type: CUDA0"]
    B1 --> B3["ggml_backend: stream and kernels"]
    B2 --> B4["ggml_backend_buffer: device memory"]
    C --> C1["ggml_backend_device: MTL0"]
    F["ggml_backend_sched"] --> B3
    F --> C2["Metal backend"]
    C1 --> C2
    G["llama_model_loader"] --> B4
    H["llama_context graph"] --> F
```

The important idea: the **scheduler** sits between the model graph and the backends. It cuts the graph into **splits**. Each split runs on one backend. So a model can have some layers on the GPU and some on the CPU, in one graph.

## What this part does

This part answers one question: how does a tensor graph reach a GPU, and what happens there?

The GPU folders hold the vendor code. Each folder turns one framework into the ggml backend interface. The shared interface lives in `ggml/src/ggml-backend-impl.h`. The public part lives in `ggml/include/ggml-backend.h`.

A backend provides five small interfaces:

| Interface | Struct | What it does |
|---|---|---|
| Backend registry | `ggml_backend_reg_i` | Names the backend and lists its devices. Also gives extra function pointers. |
| Device | `ggml_backend_device_i` | Reports name, memory, type. Creates a backend. Gives buffer types. Says which ops it supports. |
| Backend (compute stream) | `ggml_backend_i` | Runs a graph. Copies tensors asynchronously. Records and waits on events. |
| Buffer type | `ggml_backend_buffer_type_i` | Allocates buffers. Reports alignment and per-tensor allocation size. |
| Buffer | `ggml_backend_buffer_i` | Sets and gets tensor data. Copies between buffers. Clears memory. |

The structs are plain C structs of function pointers. `ggml/src/ggml-backend-impl.h` defines them, and sets `GGML_BACKEND_API_VERSION` to 3. A backend fills the function pointers with its own functions. Nothing else is needed. That is why so many backends can live side by side.

`ggml/include/ggml-backend.h` defines the device kinds:

| Device type | Meaning |
|---|---|
| `GGML_BACKEND_DEVICE_TYPE_CPU` | CPU on system memory. |
| `GGML_BACKEND_DEVICE_TYPE_GPU` | GPU with its own memory. |
| `GGML_BACKEND_DEVICE_TYPE_IGPU` | Integrated GPU that uses host memory. |
| `GGML_BACKEND_DEVICE_TYPE_ACCEL` | Host accelerator used with the CPU backend, like BLAS. |
| `GGML_BACKEND_DEVICE_TYPE_META` | Wrapper around several devices for tensor parallelism. |

Each device also reports capabilities in `ggml_backend_dev_caps`: `async`, `host_buffer`, `buffer_from_host_ptr`, `events`, `mmap_support` and `fast_async_host_input`. The scheduler and the model loader read these flags to choose a fast path.

## File map

| Path | Files | Role |
|---|---|---|
| `ggml/src/ggml-backend-impl.h` | 1 | The internal interfaces shown above. |
| `ggml/src/ggml-backend.cpp` | 1 | Scheduler, allocator glue, graph split and compute. |
| `ggml/src/ggml-backend-reg.cpp` | 1 | Backend registry, static and dynamic loading. |
| `ggml/include/ggml-cuda.h` | 1 | CUDA public API. |
| `ggml/src/ggml-cuda/` | 347 | NVIDIA CUDA kernels and backend, also used for HIP and MUSA. |
| `ggml/src/ggml-metal/` | 60 | Apple Metal backend, ops, fusion, tuning, and `kernels/` with 44 entries. |
| `ggml/src/ggml-vulkan/` | 235 | Vulkan backend plus `vulkan-shaders/` with about 216 GLSL shaders. |
| `ggml/src/ggml-sycl/` | 189 | Intel SYCL backend, one `.hpp` per op family. |
| `ggml/src/ggml-hip/` | 1 | Only `CMakeLists.txt`. HIP reuses the CUDA sources. |
| `ggml/src/ggml-musa/` | 3 | MUSA (Moore Threads) glue, `mudnn.cu`. |
| `ggml/src/ggml-blas/` | 2 | BLAS host accelerator. |
| `ggml/src/ggml-rpc/` | 8 | RPC client and server over sockets. |
| `ggml/src/ggml-opencl/` | 388 | OpenCL backend, `kernels/` with `.cl` sources. |
| `ggml/src/ggml-cann/` | 7 | Huawei Ascend backend via aclnn operators. |
| `ggml/src/ggml-webgpu/` | 67 | WebGPU backend. |
| `ggml/src/ggml-openvino/` | 129 | OpenVINO backend. |
| `ggml/src/ggml-virtgpu/` | 42 | Remoting frontend for a virtual GPU. |
| `ggml/src/ggml-hexagon/` | 163 | Qualcomm Hexagon NPU backend. |
| `ggml/src/ggml-hrx/` | 45 | HRX accelerator backend. |
| `ggml/src/ggml-et/` | 78 | ET accelerator backend. |
| `ggml/src/ggml-zdnn/` | 16 | IBM zDNN backend. |
| `ggml/src/ggml-zendnn/` | 2 | AMD ZenDNN backend. |

The CUDA folder is the biggest real kernel library. Inside it, each op has a `.cu` file and a `.cuh` header. For example `mm.cu`, `mmq.cu`, `mmvq.cu`, `mmf.cu`, `fattn.cu`, `rope.cu`, `norm.cu`, `unary.cu`, `softmax.cu`, `top-k.cu`, `topk-moe.cu`. Two folders are special. `vendors/` holds `cuda.h`, `hip.h` and `musa.h`, small compatibility headers that let one source tree build for three vendors. `template-instances/` holds 154 `.cu` files that explicitly instantiate kernel templates, so the compiler does not build every combination everywhere.

## How it works, step by step

### 1. Registration: how a backend joins the system

`ggml/src/ggml-backend-reg.cpp` holds a singleton `ggml_backend_registry`. Its constructor registers every backend that was compiled in, in a fixed order:

```
CUDA, Metal, HRX, SYCL, Vulkan, WebGPU, zDNN, VirtGPU, OpenCL, ZenDNN, Hexagon, CANN, BLAS, RPC, OpenVINO, ET, CPU
```

Vulkan has a runtime check: if `GGML_DISABLE_VULKAN` is set, it is not registered.

`register_backend()` pushes the registry entry and then registers every device of that backend:

```cpp
void register_backend(ggml_backend_reg_t reg, dl_handle_ptr handle = nullptr) {
    ...
    backends.push_back({ reg, std::move(handle) });
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
        register_device(ggml_backend_reg_dev_get(reg, i));
    }
}
```

There are two ways to register. A backend can be linked into the binary, and then its `ggml_backend_cuda_reg()` is called directly at startup. Or a backend can be a shared library. `ggml_backend_load_all()` scans a directory for `ggml-*.so` (or `.dll`), loads each one and calls its `ggml_backend_init` symbol. `GGML_BACKEND_DL_IMPL(reg_fn)` in `ggml-backend-impl.h` generates that symbol. An optional `ggml_backend_score` symbol lets a library refuse to load on an unsupported system.

### 2. CUDA: one registry, many devices

`ggml_backend_cuda_reg()` in `ggml-cuda/ggml-cuda.cu` is a lazy singleton with a mutex. The first call builds:

- one `ggml_backend_device` per exposed device,
- a `ggml_backend_cuda_device_context` per device with the device index, the name `CUDA0`, `CUDA1` and so on, a description, a lower-case PCI bus id, and `op_offload_min_batch_size`.

The device interface is the struct `ggml_backend_cuda_device_interface`. It points at functions such as `ggml_backend_cuda_device_supports_op`, `ggml_backend_cuda_device_get_buffer_type` and `ggml_backend_cuda_device_init_backend`.

`supports_op` is the gatekeeper. It first checks that all sources live on the same device. Then it switches on `op->op` and on the tensor types. If it returns false, the scheduler moves that node to another backend, usually the CPU.

`ggml_backend_cuda_init(device)` creates a `ggml_backend_cuda_context` and a `ggml_backend` struct that points at `ggml_backend_cuda_interface`. That interface supplies `graph_compute`, `synchronize`, async tensor copies and events.

Notably, CUDA also exposes **virtual devices**. `GGML_CUDA_DEVICES` can request a different number of devices than the physical count. Each virtual device then points at a physical one through `physical_device`, and memory reports are divided by `physical_share_count`. This is how multi-GPU behavior can be tested on one GPU.

### 3. CUDA memory: buffers, pools, pinned host memory

There are two layers of memory.

**Layer A: model buffers.** `ggml_backend_cuda_buffer_type(device)` returns a static `ggml_backend_buffer_type` from an array of `GGML_CUDA_MAX_DEVICES` (16) entries. Its `alloc_buffer` calls `ggml_cuda_device_malloc`, which calls `cudaMalloc`, or `cudaMallocManaged` when `GGML_CUDA_ENABLE_UNIFIED_MEMORY` is set. The returned buffer has a `ggml_backend_cuda_buffer_context` that holds the device and the pointer. Its destructor calls `cudaFree`.

The buffer type reports an alignment of 128 bytes. Its `get_alloc_size` can grow the size for two reasons. Flash Attention may need extra space, computed by `ggml_cuda_flash_attn_ext_get_alloc_size`. Quantized rows are padded to `MATRIX_ROW_PADDING`.

**Layer B: compute temporaries.** Kernels need scratch memory during a graph run. They get it from a `ggml_cuda_pool`. `ggml_backend_cuda_context` keeps `pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]`, so each device and stream has its own pool. There are three pool implementations, chosen by `new_pool_for_device`:

| Pool | When | How it works |
|---|---|---|
| `ggml_cuda_pool_vmm` | device supports VMM and `GGML_USE_VMM` is on | Reserves 32 GB of virtual address space, then maps physical chunks of `vmm_granularity` on demand. |
| `ggml_cuda_pool_leg` | otherwise | Free list of 256 cached `cudaMalloc` blocks. Best fit. New blocks get 1.05x the request. |
| `ggml_cuda_pool_debug` | `GGML_CUDA_POOL_DEBUG` set | Exact-size allocations freed immediately, so `compute-sanitizer` can find bugs. |

The VMM pool is the interesting one. It calls `cuMemAddressReserve` once, then `cuMemCreate` and `cuMemMap` when it needs more space, and `cuMemSetAccess` to grant access. Because all allocations are slices of one contiguous address range, `free()` is simple: it only moves `pool_used` back and asserts that frees happen in reverse order.

The legacy pool also has a fallback: if `cudaMalloc` fails, it synchronizes, flushes the free list, invalidates captured CUDA graphs, and retries.

**Pinned host memory.** The CUDA host buffer type gives page-locked host memory. It is used for fast copies between the CPU and the GPU. `GGML_CUDA_NO_PINNED` disables it. On Windows, `GGML_CUDA_REGISTER_HOST` defaults to 1, and on Linux to 0, because pinning an mmap'ed model hung some systems.

### 4. How a tensor gets uploaded

A tensor is uploaded through the buffer interface. For the CUDA buffer, `ggml_backend_cuda_buffer_set_tensor` does:

```cpp
CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size,
                           cudaMemcpyHostToDevice, cudaStreamPerThread));
CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
```

`get_tensor` does the reverse copy. `cpy_tensor` handles device-to-device: same physical device uses `cudaMemcpyAsync`, different devices use `cudaMemcpyPeerAsync`, unless `GGML_CUDA_NO_PEER_COPY` is defined. The batched variants `set_tensor_n` and `get_tensor_n` first try a pinned-memory path, `ggml_cuda_set_tensor_n`, and fall back to one copy per tensor.

The model loader in `src/llama-model-loader.cpp` uses these calls:

- With **mmap**, the weight file is already in memory. The loader calls `ggml_backend_tensor_alloc(buf_mmap, cur, data)`, so the CUDA buffer wraps a host pointer. No copy happens.
- With a **host** buffer, the file is read straight into `cur->data`.
- Otherwise it reads the file in chunks into pinned host buffers and calls `ggml_backend_tensor_set_async`, with events to order the reuse of the buffers.

### 5. CUDA kernel families

`ggml_cuda_compute_forward` in `ggml-cuda/ggml-cuda.cu` is one big switch over `dst->op`. It covers about 100 ops: `ADD`, `MUL`, `NORM`, `RMS_NORM`, `ROPE`, `SOFT_MAX`, `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `SSM_SCAN`, `TOP_K`, and many more. Each case calls a `ggml_cuda_*` function from the matching `.cu` file.

The matmul family is the most important, and `ggml-cuda/mm.cu` chooses between them in this order:

| Kernel | Function | Used for |
|---|---|---|
| MMVF | `ggml_cuda_mul_mat_vec_f` | Float weights, fast vector-matrix multiply, best when there are no tensor cores or the weight matrix is thin. |
| MMF | `ggml_cuda_mul_mat_f` | Float types with tensor cores. |
| MMVQ | `ggml_cuda_mul_mat_vec_q` | Quantized weights, batch up to `MMVQ_MAX_BATCH_SIZE` (8). One warp handles rows and dequantizes on the fly. |
| MMQ few | `ggml_cuda_mul_mat_q_few` | Few rows, for types like F8_E4M3. |
| MMQ | `ggml_cuda_mul_mat_q` | Quantized weights, larger batches. Tiles are dequantized into shared memory and fed to tensor cores or DP4A. |
| cuBLAS | `ggml_cuda_mul_mat_cublas` | Fallback: `cublasGemmEx` or `cublasGemmStridedBatchedEx`. |

Two compile-time switches force the choice: `GGML_CUDA_FORCE_MMQ` and `GGML_CUDA_FORCE_CUBLAS`. The dispatch is per architecture. `ggml_cuda_info().devices[id].cc` is the compute capability, and `mmq-config-*.cuh` files hold per-architecture tile configurations for Ampere, Blackwell, CDNA, GCN, Pascal, RDNA2, RDNA3, RDNA4 and RDNA3.5.

**Flash attention** is `GGML_OP_FLASH_ATTN_EXT` handled in `fattn.cu`. `ggml_cuda_get_best_fattn_kernel` chooses one of four outcomes:

| Kernel | Meaning |
|---|---|
| `BEST_FATTN_KERNEL_TILE` | Generic tiled kernel, works without tensor cores. |
| `BEST_FATTN_KERNEL_VEC` | Vector kernel, best for one or two queries. |
| `BEST_FATTN_KERNEL_MMA_F16` | Tensor-core kernel with FP16 inputs, the usual fast path. |
| `BEST_FATTN_KERNEL_NONE` | Unsupported. |

The choice depends on head size `Q->ne[0]`, the GQA ratio, whether K or V are quantized, the mask, the batch size and the vendor. For example, on Volta tensor cores are only used for larger matrices, and on AMD MFMA there is a minimum batch size. Head sizes are compiled for 40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512 and 576. That is why `template-instances/` exists: it keeps compile time and binary size bounded.

The other families are simpler files with the same pattern: `norm.cu` for `NORM`, `GROUP_NORM`, `L2_NORM`, `RMS_NORM`; `rope.cu` for RoPE in normal and backward form; `unary.cu` for 20-plus unary ops; `softmax.cu`; `top-k.cu`; `argsort.cu`; `conv2d.cu`, `im2col.cu` and others for convolution; `ssm-scan.cu`, `wkv.cu`, `gated_delta_net.cu` for recurrent models.

**MoE** is `MUL_MAT_ID`. `ggml_cuda_mul_mat_id` routes rows to experts, and then reuses the same MMVQ, MMF and MMQ kernels with an `ids` tensor. There are also fused MoE paths: `topk-moe.cu` fuses softmax, argsort, get_rows and normalization in the router, and `moe-weighted-reduction.cu` fuses the weighted sum of expert outputs.

**Fusion** is `ggml-cuda/fusion.cu`. `ggml_cuda_try_fuse` looks at a node and tries a list of patterns: SSM conv plus history, GDN prologue, shared-expert matmul, MoE weighted reduction, GDN and SSM cache writes, top-k MoE. Each pattern checks the op sequence, the shapes, the types and the memory ranges, so the fused kernel writes only where it is safe.

### 6. CUDA graphs: capture and replay a decode step

A decode step runs the same graph many times with the same shapes. CUDA graphs turn that into one replay.

The machinery is in `ggml-cuda/graph.cuh` and `ggml-cuda.cu`:

- A graph is cached per **first node pointer**. `ggml_cuda_graph_get_key` returns `cgraph->nodes[0]`.
- `ggml_cuda_graph` holds a list of `instances`, one `cudaGraphExec_t` per chunk, plus saved node properties so a change can be detected.
- `ggml_cuda_graph_update_required` compares node count, source pointers, shapes and strides with the saved properties.

The state machine in `ggml_backend_cuda_graph_compute` is:

1. If the graph is new or changed, run it normally. This is warmup.
2. Warmup needs two calls with no property change on the second call.
3. Then capture starts: `cudaStreamBeginCapture`.
4. Nodes are launched normally while capturing. CUDA records them.
5. Every `GGML_CUDA_GRAPH_CHUNK_SIZE` nodes (default 512), capture ends, the chunk is instantiated or updated, and it is launched. A new capture begins.
6. When the graph is stable, later calls skip the launch loop and only call `cudaGraphLaunch` for each chunk.

Chunking has a reason. The GPU can run chunk 0 while the host enqueues chunk 1. The code also refuses to cut inside a fused group or an open concurrent region.

A failed `cudaGraphExecUpdate` is not fatal: the code destroys the executable and instantiates a new one. On Hopper, cluster dimensions are also compared, because `cudaGraphExecUpdate` keeps stale cluster dimensions.

Graphs are disabled when the compute capability is below Volta, when `GGML_CUDA_DISABLE_GRAPHS` is set, or when pool debug is on. Cached graphs are evicted after 10 seconds of no use.

Freeing pooled memory invalidates graphs, because a captured graph may still reference a freed pointer. That is why `ggml_cuda_pool_leg::invalidate_cuda_graphs` clears the graph cache.

CUDA graphs also interact with **concurrent streams**. A `ggml_cuda_concurrent_event` describes a region that runs on several streams. It has a fork event, one join event per stream, and a map from node to stream. `is_valid()` checks that no two branches write to overlapping memory ranges and that no node reads from another branch. If valid, the main stream records the fork event, the other streams wait on it, and at the join node the main stream waits for all join events.

### 7. How the graph splits across backends

`ggml_backend_sched` in `ggml/src/ggml-backend.cpp` is the piece that connects the model to several backends. Its main call is `ggml_backend_sched_split_graph`:

```text
pass 1: for every leaf and node, if it already has a buffer,
        ask which backend supports that buffer type and the op
pass 2: expand GPU assignments up and down the node list
        (the CPU is skipped, so it only gets what no GPU wants)
pass 3: expand the rest over any backend that supports the node
then:   walk the nodes, start a new split when the backend changes,
        drop empty splits, copy split inputs to the next backend,
        allocate each split with the graph allocator
```

A `ggml_backend_sched_split` holds `backend_id`, `i_start`, `i_end`, a list of inputs that must be copied, and a `ggml_cgraph` view of that slice.

Two engine choices matter:

- The backends are passed in priority order. `ggml_backend_sched_backend_from_buffer` takes the first backend that supports both the buffer type and the op. In llama.cpp the CPU is last.
- `sched->n_copies` enables pipeline parallelism. When enabled, each backend has several copies of the graph buffers and events connect them, so GPU 0 can compute layer N while GPU 1 still computes layer N-1. `src/llama-context.cpp` turns this on only when there are several devices, all layers are offloaded, split mode is layer, KQV is offloaded, and there are no tensor overrides or MoE cache.

### 8. Metal: command buffers, encoders, fusion, residency

Metal is in `ggml/src/ggml-metal/`. It is Objective-C++ (`.m` files) mixed with C++ (`.cpp`). The device is `ggml_metal_device` in `ggml-metal-device.m`. It holds the `MTLDevice`, one global `MTLCommandQueue` shared by all Metal backends, a residency-set collection, the shader library and properties.

Metal has three buffer types, all registered by `ggml-metal.cpp`:

| Name | Storage |
|---|---|
| `MTL0` | Shared memory, visible to both the CPU and the GPU. |
| `MTL0_Private` | Private GPU memory. |
| `MTL0_Mapped` | Wraps an existing host pointer, for mmap'ed models. |

**Residency sets.** On macOS 15 and later, `MTLResidencySet` keeps buffers wired in GPU memory. `ggml_metal_rsets_init` starts a background thread that calls `requestResidency` every 5 ms while the sets are in use. It stops after `keep_alive_s`, 3 minutes by default, set by `GGML_METAL_RESIDENCY_KEEP_ALIVE_S`. `ggml_metal_graph_compute` calls `ggml_metal_device_rsets_keep_alive` to restart that timer. A dummy GPU operation works around a driver bug where residency memory is not released without GPU work.

**Command buffers and encoders.** A graph is encoded into one or more `MTLCommandBuffer`s, each with a compute encoder. `ggml_metal_encoder_init` creates either a normal encoder or, when `concurrent` is true, one with `MTLDispatchTypeConcurrent`. The encoder wrapper in `ggml-metal-device.m` sets pipeline state, buffers, bytes, threadgroup memory and dispatches.

**Parallel encoding.** `ggml_metal_graph_compute` in `ggml-metal-context.m` encodes the first `max(64, 10% of nodes)` on the main thread. It then splits the rest over `n_cb` worker threads, each with its own command buffer. `n_cb` is 1 by default. The split boundaries are moved to the end of a fusion group, because a fusion cannot span two command buffers.

With `n_cb == 1` there is a special chunked path. It encodes 256 nodes per command buffer and commits each one immediately, so the GPU runs one chunk while the host encodes the next.

**Fusion.** `ggml-metal-fusion.cpp` holds one table of fusion patterns, and `ggml-metal-fusion.h` explains the design: the table is the single source of truth. Both the graph optimizer and the op encoders consult it. The patterns include `RMS_NORM + MUL`, `NORM + MUL + ADD`, `ADD` chains, `MUL + SIN + SQR + MUL + ADD` (snake), MoE routing (`SOFT_MAX + ARGSORT + GET_ROWS`), MoE reduction, `SSM_CONV + SILU`, and `MUL_MAT + ADD`. A group can hold at most 16 nodes (`GGML_METAL_FUSION_MAX`).

### 9. Vulkan: shaders, pipelines, descriptors

Vulkan is in `ggml/src/ggml-vulkan/`. `ggml-vulkan.cpp` is 21,149 lines. The shaders are GLSL compute shaders in `vulkan-shaders/`, about 216 of them, such as `mul_mm.comp`, `mul_mat_vec.comp` and `flash_attn.comp`.

The build generates C++ code from the shaders. `vulkan-shaders-gen` compiles each shader to SPIR-V and embeds it as a byte array. `ggml-vulkan-codegen.cpp` handles generating shader variants and epilogues at runtime.

`vk_pipeline_struct` in `ggml-vulkan-types.h` is the pipeline:

| Field | Meaning |
|---|---|
| `shader_module`, `layout`, `pipeline` | Vulkan objects. |
| `push_constant_size`, `parameter_count` | Interface of the shader. |
| `wg_denoms` | Workgroup divisors for the dispatch size. |
| `compiled`, `compile_pending`, `register_count` | Lazy compile state. |
| `specialization_constants` | Values baked in at pipeline creation. |
| `next` | Chain of variants, for example 64-bit indexing. |

Pipelines are created lazily. `ggml_vk_load_shaders` fills the device's pipeline fields, but each pipeline is only compiled when first requested, so startup is fast.

A dispatch is `ggml_vk_dispatch_pipeline` in `ggml-vulkan-common.h`. It:

1. Computes the workgroup count as `CEIL_DIV(elements, wg_denoms)` and checks the device limits.
2. Gets a descriptor set from the context pool.
3. Writes the buffer bindings into the set, skipping the write if the same set already holds the same bindings.
4. Pushes the push constants.
5. Binds the pipeline and descriptor set.
6. Calls `dispatch`.

Vulkan also has its own graph capture: `ggml_backend_vk_graph_compute` can record the command buffers once and replay them, like CUDA graphs. It also runs an optional codegen path that builds epilogues for fused ops.

### 10. SYCL, HIP, RPC and BLAS: same interface, other engines

**SYCL** (`ggml/src/ggml-sycl/`) targets Intel GPUs with oneAPI. It is derived from the CUDA backend through Intel's `dpct` migration tool, and `dpct/` is in the folder. The context is `ggml_backend_sycl_context` in `common.hpp`. It holds `queue_ptr qptrs[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_STREAMS]`, per-device memory pools, and optional oneDNN objects. Kernels are SYCL free functions in `.hpp` files, one per family: `norm.hpp`, `mmq.hpp`, `fattn.hpp` and so on. `backend.hpp` includes them all. SYCL provides the `ggml_backend_split_buffer_type` proc address used by row split mode, see `ggml-sycl.cpp`. Hexagon provides it too. Optional oneDNN SDPA and a SYCL graph mode exist behind build flags.

**HIP** has no kernels of its own. `ggml-hip/CMakeLists.txt` globs `../ggml-cuda/*.cu`, finds `hip`, `hipblas` and `rocblas`, and compiles the CUDA sources with the HIP compiler. `ggml/include/ggml-cuda.h` then defines `GGML_CUDA_NAME` as `"ROCm"` and `GGML_CUBLAS_NAME` as `"hipBLAS"`. The `vendors/hip.h` header maps CUDA names to HIP. This is a deliberate design: one kernel library, three vendors.

**RPC** (`ggml/src/ggml-rpc/`) makes a remote machine look like a local backend. `ggml_backend_rpc_reg()` gives a registry whose devices are remote. The client sends messages over a socket and the server executes them on its own local backends. The protocol is a fixed list of commands in `ggml-rpc.cpp`: `ALLOC_BUFFER`, `SET_TENSOR`, `GET_TENSOR`, `GRAPH_COMPUTE`, `GET_DEVICE_MEMORY`, `HELLO` and more. `ggml-rpc.h` sets `RPC_PROTO_MAJOR_VERSION` to 12 and asserts that `GGML_OP_COUNT` still matches, so a protocol change is noticed at compile time. `transport.cpp` holds the socket send and receive loops.

**BLAS** (`ggml/src/ggml-blas/`) is a host accelerator. It registers an `ACCEL` device and uses `cblas_sgemm` for matrix multiplication when weights are already in host memory. It supports only a few ops, checked by `ggml_backend_blas_device_supports_op`. It can use Accelerate, MKL, BLIS, NVPL or plain cblas.

### 11. The rest of the family

All of these follow the same recipe: `ggml_backend_<x>_reg()` plus a device, a buffer type and a compute interface.

| Backend | Framework | Notes |
|---|---|---|
| CANN | Huawei Ascend ACL | Uses `aclnn` library operators, for example `aclnnTransMatmulWeight`, with ACL tensors and its own pools. |
| OpenCL | OpenCL | Kernel sources in `kernels/*.cl` compiled at runtime, with a program cache and Adreno-specific repacking. |
| MUSA | Moore Threads | Reuses the CUDA sources with `vendors/musa.h`, plus `mudnn.cu`. |
| WebGPU | WebGPU | Runs in browsers, `GGML_WEBGPU_NAME` is `"WebGPU"`. |
| OpenVINO | Intel OpenVINO | `"OPENVINO"` backend with device-specific buffer types. |
| VirtGPU | virtio-gpu | Frontend that forwards work to a host-side backend. |
| zDNN | IBM zDNN | Accelerator for IBM Z hardware. |
| ZenDNN | AMD ZenDNN | CPU accelerator from AMD. |
| Hexagon | Qualcomm Hexagon | Device name `"HTP"`, the NPU. |
| HRX | HRX | `"HRX"` accelerator. |
| ET | ET | `"ET"` accelerator. |

## Key data structures

| Struct | File | Fields that matter |
|---|---|---|
| `ggml_backend_reg` | `ggml-backend-impl.h` | `api_version`, `iface`, `context` |
| `ggml_backend_device` | `ggml-backend-impl.h` | `iface`, `reg`, `context` |
| `ggml_backend` | `ggml-backend-impl.h` | `guid`, `iface`, `device`, `context` |
| `ggml_backend_buffer_type` | `ggml-backend-impl.h` | `iface`, `device`, `context` |
| `ggml_backend_buffer` | `ggml-backend-impl.h` | `iface`, `buft`, `context`, `size`, `usage` |
| `ggml_backend_sched` | `ggml-backend.cpp` | `backends[]`, `bufts[]`, `galloc`, `splits`, `n_splits`, `n_copies`, `events[][]` |
| `ggml_backend_sched_split` | `ggml-backend.cpp` | `backend_id`, `i_start`, `i_end`, `inputs`, `graph` |
| `ggml_cuda_device_info` | `common-context.cuh` | `device_count`, `physical_device_count`, per-device `cc`, `nsm`, `smpb`, `vmm`, `total_vram`, `warp_size`, `physical_device` |
| `ggml_backend_cuda_context` | `common-context.cuh` | `streams[][]`, `cublas_handles[][]`, `pools[][]`, `cuda_graphs`, `curr_stream_no` |
| `ggml_cuda_pool` | `common-context.cuh` | virtual `alloc(size, actual_size)` and `free(ptr, size)` |
| `ggml_cuda_graph` | `graph.cuh` | `instances`, `num_nodes`, `node_props`, `warmup_complete`, `uid` |
| `ggml_cuda_concurrent_event` | `graph.cuh` | `join_events`, `fork_event`, `n_streams`, `stream_mapping`, `join_node` |
| `ggml_metal` | `ggml-metal-context.m` | `dev`, `lib`, `n_cb`, `cb_start[]`, `cmd_bufs[]`, `use_concurrency`, `finfo` |
| `vk_pipeline_struct` | `ggml-vulkan-types.h` | `shader_module`, `layout`, `pipeline`, `push_constant_size`, `parameter_count`, `wg_denoms` |
| `ggml_backend_sycl_context` | `ggml-sycl/common.hpp` | `qptrs[][]`, `pools[]`, dnnl maps, graph map |

## Pseudocode

Simplified scheduler split, from `ggml_backend_sched_split_graph`:

```cpp
// 1. assign a backend to every node that already has a buffer
for (node : graph->nodes) {
    id = backend_from_buffer(node->buffer, node);   // first backend that supports both
    if (id != -1) node_backend[id_of(node)] = id;
}

// 2. expand GPU regions up and down (CPU is the last backend, skipped)
cur = -1;
for (node : graph->nodes) {                     // downward
    if (node_backend[node] == n_backends - 1) cur = -1;      // CPU resets
    else if (node_backend[node] != -1)          cur = node_backend[node];
    else if (cur != -1) set_if_supported(node, cur);
}
// same loop in reverse for the upward expansion

// 3. cut the graph where the backend changes
int start = 0;
for (i = 1; i <= n_nodes; i++) {
    if (i == n_nodes || node_backend[i] != node_backend[start]) {
        if (i > start) add_split(node_backend[start], start, i);
        start = i;
    }
}

// 4. for each split, copy tensors produced elsewhere, then allocate
for (split : splits) {
    for (input : split.inputs) copy_to(input, split.backend);
    ggml_gallocr_alloc_graph(sched->galloc, &split.graph, split.backend);
}
```

Simplified CUDA graph capture and replay, from `ggml-cuda.cu`:

```cpp
graph = cuda_graphs[first_node_ptr];               // one graph per first node
changed = compare_node_properties(graph, cgraph);

if (changed) { graph->warmup_complete = false; graph->uid = cgraph->uid; }

if (!graph->warmup_complete) {
    if (!changed) graph->warmup_complete = true;    // 2nd stable call
    run_nodes_normally();                          // warmup
    return;
}

if (graph->instances.empty()) {                     // capture
    cudaStreamBeginCapture(stream);
    for (chunk of nodes) {
        run_chunk_nodes();                         // recorded, not executed
        cudaStreamEndCapture(stream, &cg);
        cudaGraphInstantiate(&exec[chunk], cg);
        cudaGraphLaunch(exec[chunk], stream);       // runs the chunk
        cudaStreamBeginCapture(stream);
    }
} else {                                           // replay
    for (exec : graph->instances) cudaGraphLaunch(exec, stream);
}
```

Simplified Metal encode, from `ggml-metal-context.m`:

```cpp
n_main = max(64, 0.1 * gf->n_nodes);
for (chunk of 256 nodes starting at i0) {           // n_cb == 1 fast path
    i1 = end_of_fusion_group(chunk);
    cmd_buf = queue.commandBufferWithUnretainedReferences();
    encoder = cmd_buf.computeCommandEncoder();
    for (idx = i0..i1) {
        fused = ggml_metal_fusion_next(gf, idx);     // shared fusion table
        encode_one_or_fused(encoder, fused);
    }
    encoder.endEncoding();
    cmd_buf.commit();                              // GPU starts this chunk now
}
```

Simplified Vulkan dispatch, from `ggml-vulkan-common.h`:

```cpp
wg0 = CEIL_DIV(elements[0], pipeline->wg_denoms[0]);
wg1 = CEIL_DIV(elements[1], pipeline->wg_denoms[1]);
wg2 = CEIL_DIV(elements[2], pipeline->wg_denoms[2]);
set = descriptor_sets[next_index++];
update_descriptor_set(set, buffers);                // skipped if unchanged
cmd.pushConstants(pipeline->layout, 0, push_constants);
cmd.bindPipeline(COMPUTE, pipeline->pipeline);
cmd.bindDescriptorSets(COMPUTE, pipeline->layout, 0, { set });
cmd.dispatch(wg0, wg1, wg2);
```

## Knobs

Command-line options in `common/arg.cpp`:

| Option | Env var | Effect |
|---|---|---|
| `-ngl`, `--gpu-layers`, `--n-gpu-layers` | `LLAMA_ARG_N_GPU_LAYERS` | Layers to keep in VRAM: a number, `auto` or `all`. |
| `-dev`, `--device` | `LLAMA_ARG_DEVICE` | Devices to offload to. `--list-devices` prints them. |
| `-sm`, `--split-mode` | `LLAMA_ARG_SPLIT_MODE` | `none`, `layer`, `row` or `tensor`. |
| `-ts`, `--tensor-split` | `LLAMA_ARG_TENSOR_SPLIT` | Fraction of the model per GPU, for example `3,1`. |
| `-mg`, `--main-gpu` | `LLAMA_ARG_MAIN_GPU` | GPU for intermediate results and KV in row mode. |
| `-ot`, `--override-tensor` | `LLAMA_ARG_OVERRIDE_TENSOR` | Force a buffer type per tensor name pattern. |
| `-cmoe`, `--cpu-moe` | `LLAMA_ARG_CPU_MOE` | Keep all MoE expert weights on the CPU. |
| `-ncmoe`, `--n-cpu-moe` | `LLAMA_ARG_N_CPU_MOE` | Keep experts of the first N layers on the CPU. |
| `-nkvo`, `--no-kv-offload` | `LLAMA_ARG_KV_OFFLOAD` (negative form) | Keep the KV cache on the CPU. |
| `-fa`, `--flash-attn` | `LLAMA_ARG_FLASH_ATTN` | `on`, `off` or `auto`. |
| `--op-offload` | - | Let the scheduler offload individual ops, not only by buffer type. |
| `-fit`, `--fit` | - | Adjust unset arguments to fit device memory. |

How `n_gpu_layers` is used: `src/llama-model.cpp` computes `i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)` and assigns each layer to a device. Layers before that index go to the CPU buffer list. The rest are distributed over the GPU devices by the tensor split. The input layer always stays on the CPU, because the benefit of offloading it is small. The output layer is assigned like one more repeating layer.

Environment variables read by the CUDA backend:

| Variable | Effect |
|---|---|
| `GGML_CUDA_DEVICES` | Number of virtual devices to expose. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | Use `cudaMallocManaged`. |
| `GGML_CUDA_NO_PINNED` | Disable pinned host memory. |
| `GGML_CUDA_REGISTER_HOST` | Pin mmap'ed model memory (default 0 on Linux, 1 on Windows). |
| `GGML_CUDA_P2P` | Enable peer access between devices. |
| `GGML_CUDA_DISABLE_FUSION` | Turn off op fusion. |
| `GGML_CUDA_DISABLE_GRAPHS` | Turn off CUDA graphs. |
| `GGML_CUDA_GRAPH_CHUNK_SIZE` | Nodes per captured CUDA graph chunk, default 512. |
| `GGML_CUDA_GRAPH_DEBUG` | Graph debug logs. |
| `GGML_CUDA_GRAPH_OPT` | Graph optimization option. |
| `GGML_CUDA_POOL_DEBUG` | Use the debug memory pool. |
| `GGML_CUDA_PDL` | Enable programmatic dependent launch. |
| `GGML_CUDA_ALLREDUCE` | Choose the multi-GPU allreduce path. |
| `GGML_OP_OFFLOAD_MIN_BATCH` | Minimum batch for `offload_op`, default 32. |

Metal: `GGML_METAL_DEVICES`, `GGML_METAL_CONCURRENCY_DISABLE`, `GGML_METAL_GRAPH_DEBUG`, `GGML_METAL_GRAPH_OPTIMIZE_DISABLE`, `GGML_METAL_CAPTURE_COMPUTE`, `GGML_METAL_RESIDENCY_KEEP_ALIVE_S`, `GGML_METAL_NO_RESIDENCY`, `GGML_METAL_TENSOR_DISABLE`, `GGML_METAL_TENSOR_ENABLE`, `GGML_METAL_BF16_DISABLE`, `GGML_METAL_SHARED_BUFFERS_DISABLE`, `GGML_METAL_SHARED_BUFFERS_ENABLE`, `GGML_METAL_FUSION_DISABLE`, `GGML_METAL_FUSION_DEBUG`.

Vulkan: `GGML_DISABLE_VULKAN`, plus many `GGML_VK_*` variables, for example `GGML_VK_DISABLE_COOPMAT`, `GGML_VK_DISABLE_BFLOAT16`, `GGML_VK_DISABLE_ASYNC`, `GGML_VK_FORCE_MAX_BUFFER_SIZE`, `GGML_VK_DISABLE_GRAPH_OPTIMIZE`.

Build options in `ggml/CMakeLists.txt`: `GGML_CUDA`, `GGML_CUDA_GRAPHS`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_FORCE_CUBLAS`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_FA`, `GGML_CUDA_FA_ALL_QUANTS`, `GGML_CUDA_NCCL`, `GGML_METAL`, `GGML_VULKAN`, `GGML_SYCL`, `GGML_HIP`, `GGML_BLAS`, `GGML_RPC`.

## How it connects

- **ggml core (section 03)** defines `ggml_tensor`, `ggml_cgraph` and the op enum. Every backend switches on that enum.
- **The scheduler and allocator** are in `ggml/src/ggml-backend.cpp` and `ggml-alloc.c`. The scheduler uses the graph allocator once per split.
- **llama model loading (section 05)** picks buffer types per layer (`src/llama-model.cpp`) and uploads weights (`src/llama-model-loader.cpp`).
- **llama context (section 06)** creates the backend list, decides pipeline parallelism, and calls `ggml_backend_sched_graph_compute_async` for each evaluation.
- **Quantization (section 04)** defines the block types that `mmq`, `mmvq` and the Vulkan dequant shaders decode.
- **The CLI (section 10)** owns the flags in `common/arg.cpp`.

The flow of one decode step looks like this:

```mermaid
flowchart LR
    A["llama_context: build graph"] --> B["ggml_backend_sched_split_graph"]
    B --> C["split 0: CUDA0"]
    B --> D["split 1: CUDA1"]
    B --> E["split 2: CPU"]
    C --> F["CUDA graph replay"]
    D --> G["CUDA graph replay"]
    E --> H["CPU graph compute"]
    F --> I["ggml_backend_sched: next split"]
    G --> I
    H --> I
    I --> J["output tensors"]
```

The key point is that the backends never see the whole model. They see a slice of the graph, with all inputs already copied to their memory. That is what makes CPU plus GPU hybrid inference, multi-GPU, RPC and tensor parallelism all fit in one design.

## Not confirmed

- The exact shader count in `ggml-vulkan/vulkan-shaders/` is approximate: the directory has 217 entries, and a few of them are build files, not shaders.
- The per-backend one-line descriptions of WebGPU, OpenVINO, VirtGPU, zDNN, ZenDNN, Hexagon, HRX and ET come from their headers and registry names. I did not read their kernels in depth.
- `ggml_backend_cuda_reg_get_proc_address` is the only place I checked for the CUDA extra entry points. Other backends may export different sets.
- SYCL oneDNN and graph support depend on build flags (`GGML_SYCL_DNNL`, `GGML_SYCL_GRAPH`). I did not verify which flags are on by default.
- The claim that `default_tensor_split` is not consumed outside `ggml-cuda.cu` in this commit is based on a repository-wide grep, not on reading every caller.
