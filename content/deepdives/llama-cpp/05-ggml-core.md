# 05. ggml core: tensors, graphs, allocator and backend interface

> Scope: `ggml/include/ggml.h`, `ggml/include/ggml-alloc.h`, `ggml/include/ggml-backend.h`, `ggml/src/ggml.c`, `ggml/src/ggml.cpp`, `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-backend-reg.cpp`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-quants.{c,h}`, `ggml/src/ggml-common.h`, `ggml/src/ggml-impl.h`, `ggml/src/ggml-opt.cpp`, `ggml/src/ggml-threading.*`. Source: llama.cpp commit 6a72ead.

## In one picture

ggml is the tensor library under llama.cpp. It holds tensor metadata and data. It builds a compute graph. It decides which hardware runs each part of the graph. llama.cpp never calls a kernel directly. It calls ggml op constructors, and ggml does the rest.

The picture below shows the layers, from a tensor in memory to a running backend.

```mermaid
flowchart TD
    A["ggml_init: one memory pool"] --> B["ggml_tensor: shape, type, op, src"]
    B --> C["op constructors, e.g. ggml_mul_mat"]
    C --> D["ggml_cgraph: nodes in compute order"]
    D --> E["ggml_backend_sched"]
    E --> F["ggml_gallocr: assigns addresses"]
    F --> G["ggml_backend_buffer"]
    E --> H["ggml_backend: CPU, CUDA, Metal, Vulkan"]
    G --> I["graph compute"]
    H --> I
    J["ggml-backend-reg: registry of backends"] --> H
    K["type_traits and block layouts"] --> B
    K --> I
```

Read it in three bands. The top band is the core in `ggml.c`: a context, tensors, and a graph. The middle band is the C++ backend layer in `ggml-backend.cpp` and `ggml-alloc.c`: a scheduler, an allocator, and buffers. The bottom band is the hardware and the number formats.

## What this part does

ggml has three jobs.

1. **Represent data.** A `ggml_tensor` has a type, a shape, strides, an optional data pointer, and an operation that produced it. The type table in `ggml.c` and the block layouts in `ggml-common.h` say how many bytes each element takes.
2. **Describe computation.** Op constructors such as `ggml_mul_mat()` create a result tensor and link it to its inputs. `ggml_build_forward_expand()` then walks the links and writes a flat, ordered list of nodes into a `ggml_cgraph`.
3. **Run it.** `ggml_backend_sched` assigns each node to a backend, splits the graph where the backend changes, and asks `ggml_gallocr` to place tensors in memory. Each backend then computes its own sub-graph.

The public header `ggml.h` (2935 lines) declares all of this. `ggml-impl.h` holds the internal pieces: the hash set, the `ggml_cgraph` struct, logging macros and op-param helpers. `ggml-backend-impl.h` holds the backend vtables. The `.cpp` and `.c` files implement them.

A note on size. The core is large but regular. `ggml.c` is 8470 lines, and most of it is one small function per op: check shapes, make a tensor, set `op` and `src`, store scalar arguments. `ggml-quants.c` is 5875 lines, and most of it is one quantize and one dequantize function per type. This section describes the mechanisms, not every op.

## File map

| File | Lines | Role |
|---|---|---|
| `ggml/include/ggml.h` | 2935 | Public C API: tensor struct, op and type enums, op constructors, graph API, threadpool params. |
| `ggml/include/ggml-alloc.h` | 95 | API of the tensor allocator and the graph allocator (`ggml_gallocr_*`). |
| `ggml/include/ggml-backend.h` | 496 | Public backend API: buffers, backends, devices, registry, scheduler. |
| `ggml/src/ggml.c` | 8470 | Core: context arena, tensor creation, type table, op constructors, graph build, backward pass, quantization entry points. |
| `ggml/src/ggml.cpp` | 26 | Installs a terminate handler that prints a backtrace on an uncaught C++ exception. |
| `ggml/src/ggml-alloc.c` | 1266 | `ggml_tallocr` bump allocator, dynamic multi-chunk allocator, graph allocator with memory reuse. |
| `ggml/src/ggml-backend.cpp` | 3245 | Backend/buffer/device wrappers, tensor copies, graph copy, and the backend scheduler. |
| `ggml/src/ggml-backend-reg.cpp` | 607 | Registry singleton: built-in backends, device list, dynamic loading of backend libraries. |
| `ggml/src/ggml-backend-meta.cpp` | 2767 | "Meta" backend that wraps several devices and splits tensors across them (tensor parallelism). |
| `ggml/src/ggml-quants.c` | 5875 | Reference quantize/dequantize rows and whole-matrix quantization for every type. |
| `ggml/src/ggml-quants.h` | 121 | Declarations of those functions. |
| `ggml/src/ggml-common.h` | 1947 | Block layouts shared by all backends (CPU, CUDA, Metal, SYCL) plus shared lookup tables. |
| `ggml/src/ggml-impl.h` | 903 | Internal helpers: hash set, `ggml_cgraph`, bitset, op params, logging, FP16 conversion. |
| `ggml/src/ggml-opt.cpp` | 1094 | Small training framework: dataset, loss, backward pass and optimizer step graphs. |
| `ggml/src/ggml-threading.cpp` | 12 | One global mutex behind `ggml_critical_section_start/end`. |
| `ggml/src/ggml-threading.h` | 14 | Declarations of those two functions. |

## How it works, step by step

### 1. A context is a bump arena

`ggml_init()` (`ggml.c:1654`) creates a `ggml_context`. The context owns one memory pool: `mem_buffer` of `mem_size` bytes. If the caller passes no buffer, ggml allocates one with `ggml_aligned_malloc()`.

Everything lives in that pool. `ggml_new_object()` (`ggml.c:1775`) appends an object header at the current end, pads the size to `GGML_MEM_ALIGN` (16 bytes on 64-bit hosts), and links it after the previous object. There are three object types (`ggml.h:482`): tensor, graph and work buffer.

No object is freed on its own. `ggml_free()` frees the whole pool. `ggml_reset()` (`ggml.c:1697`) rewinds the object list to empty and keeps the pool. This is why llama.cpp uses one context for the model weights and one context per graph: the lifetime of all tensors in a context is the lifetime of the context.

`no_alloc = true` in `ggml_init_params` means that tensor data is not allocated in the pool. Only the metadata is made. Model loading uses this: tensors are created first, then a backend buffer is allocated for all of them at once.

### 2. `ggml_tensor`: a descriptor, not the data

A tensor is a small fixed-size struct (`ggml.h:521`, `GGML_TENSOR_SIZE` bytes). It describes an n-dimensional array of at most 4 dimensions (`GGML_MAX_DIMS`). The fields are in the table in "Key data structures" below.

Two fields carry the shape: `ne[i]` is the number of elements in dimension `i`, and `nb[i]` is the stride in bytes between two elements in that dimension. For a contiguous tensor:

- `nb[0] = ggml_type_size(type)`
- `nb[1] = nb[0] * (ne[0] / ggml_blck_size(type))`
- `nb[i] = nb[i-1] * ne[i-1]` for `i >= 2`

`ggml_new_tensor_impl()` (`ggml.c:1833`) writes exactly these values. A 4096x4096 F32 matrix has `nb[0] = 4` and `nb[1] = 16384`. A permuted or transposed tensor keeps the same `ne` but gets different `nb`, so `ggml_is_transposed()` is just `nb[0] > nb[1]` (`ggml.c:1513`).

Dimension 0 is the fastest-varying dimension. For a quantized type, `ne[0]` must be a multiple of the block size, because a block covers several elements. `ggml_nbytes()` (`ggml.c:1329`) computes the byte size from strides and handles block types with `ne[0]*nb[0]/blck_size` for the first dimension.

A **view** is a tensor with no data of its own. `ggml_view_tensor()` (`ggml.c:2049`) copies the shape and strides of a source and sets `view_src` to the source and `view_offs` to 0. `ggml_new_tensor_impl()` asserts that a view stays inside its source. Views are cheap: one header, no data.

### 3. Op constructors only describe work

Every op follows the same pattern. Here is `ggml_mul_mat()` in simplified form:

```c
// simplified from ggml_mul_mat_ext, ggml.c:3449
struct ggml_tensor * ggml_mul_mat_ext(ctx, a, b, scale_a, scale_b) {
    GGML_ASSERT(ggml_can_mul_mat(a, b));       // shape check
    GGML_ASSERT(!ggml_is_transposed(a));
    const int64_t ne[4] = { a->ne[1], b->ne[1], b->ne[2], b->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, ctx->compute_type, 4, ne);
    result->op     = GGML_OP_MUL_MAT;          // what to do
    result->src[0] = a;                        // arguments
    result->src[1] = b;
    if (scale_a) result->src[2] = scale_a;
    if (scale_b) result->src[3] = scale_b;
    return result;
}
```

`ggml_mul_mat()` (`ggml.c:3436`) is a wrapper around this function. The result type is the context's compute type (`ggml_set_compute_type()`, default F32), not the type of `a`.

This is the whole design. A constructor checks shapes, makes a result tensor, sets `op` and `src[]`, and sometimes stores scalar arguments in `op_params[]` with `ggml_set_op_params()` (`ggml-impl.h:180`). It computes nothing. The numbers are only produced when the graph runs.

`op_params` is 64 bytes (`GGML_MAX_OP_PARAMS`), viewed as 16 `int32` values. Helpers `ggml_get_op_params_i32()` and `ggml_get_op_params_f32()` read them back. For example, `GGML_OP_ROPE` stores the number of dimensions, the mode and the frequency base there.

### 4. Building a graph: a post-order walk

`ggml_build_forward_expand(cgraph, tensor)` (`ggml.c:7637`) calls `ggml_build_forward_impl()` (`ggml.c:7604`), which calls `ggml_visit_parents_graph()` (`ggml.c:7536`).

The walk is a recursive depth-first search in post-order:

```c
// simplified
static size_t ggml_visit_parents_graph(cgraph, node, compute) {
    if (compute && node->op != GGML_OP_NONE) {
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }
    pos = ggml_hash_find(&cgraph->visited_hash_set, node);

    if (already visited) {
        // still propagate the compute flag into sources if needed
        return pos;
    }
    mark node as visited in the hash set;
    cgraph->use_counts[pos] = 0;

    for (each of node->src[i] in cgraph->order) {
        if (src) {
            src_pos = ggml_visit_parents_graph(cgraph, src, compute);
            cgraph->use_counts[src_pos]++;     // one more user
        }
    }

    if (node->op == GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
        cgraph->leafs[cgraph->n_leafs++] = node;   // constant
    } else {
        cgraph->nodes[cgraph->n_nodes++] = node;   // computed
    }
    return pos;
}
```

A node is appended **after** all its sources. So `nodes[]` is already a valid execution order: every source appears before its user. That is the topological order, and no separate sort is needed.

Two details matter later:

- The **hash set** removes duplicates. If two branches share a tensor, it is visited once.
- `use_counts[]` counts users. The graph allocator uses it to know when a tensor's memory can be reused.

The `GGML_TENSOR_FLAG_COMPUTE` flag says "this node must actually run". `ggml_build_forward_order()` (`ggml.c:7641`) builds the order without setting the flag. `ggml_build_forward_select()` (`ggml.c:7623`) adds several branches but marks only one for compute. This keeps the graph topology constant while the computed branch changes.

The backward pass is `ggml_build_backward_expand()` (`ggml.c:7645`). It allocates `grads[]` and `grad_accs[]` arrays indexed by hash slot, marks the tensors that need gradients, then walks the nodes in reverse and calls `ggml_compute_backward()` for each. Each op's backward rule is a case in that function, and the new gradient tensors are added to the same graph with `ggml_build_forward_expand()`.

### 5. Graph storage

`ggml_new_graph_custom()` (`ggml.c:7777`) allocates one object of type `GGML_OBJECT_TYPE_GRAPH` and carves all arrays from it: nodes, leafs, use counts, hash keys, optional grads and grad accumulators, and the hash bitset. `ggml_graph_nbytes()` (`ggml.c:7751`) computes the size. The hash table is sized `ggml_hash_size(size * 2)` because it holds nodes and leafs together. `ggml_graph_overhead()` gives the bytes to reserve in a context.

`ggml_graph_dup()` with `ggml_graph_cpy()` (`ggml.c:7844`) make a copy, which the backward pass needs. `ggml_graph_view()` (`ggml.c:7826`) returns a shallow slice `[i0, i1)` of the node list, with no leafs and no gradients. The scheduler uses this to hand each backend a small graph.

### 6. Planning and computing on the CPU

Here is a common surprise: `ggml_graph_plan()` and `ggml_graph_compute()` are **not** in `ggml.c`. They are in the CPU backend, `ggml/src/ggml-cpu/ggml-cpu.c` (lines 3008 and 3594), and declared in `ggml-cpu.h`. `ggml.c` only builds graphs.

`ggml_graph_plan(cgraph, n_threads, threadpool)` walks the nodes and, for each op, computes the number of parallel tasks (`ggml_get_n_tasks`) and the size of the temporary work buffer it needs. It returns `struct ggml_cplan` (`ggml-cpu.h:12`) with `work_size`, `n_threads`, `threadpool` and an optional abort callback. The caller must allocate `work_data` of `work_size` bytes. `ggml_graph_compute_with_ctx()` does this in a ggml context.

`ggml_graph_compute(cgraph, cplan)` (`ggml-cpu.c:3594`) starts the thread pool. Every thread runs `ggml_graph_compute_thread()` (`ggml-cpu.c:3304`): a loop over the nodes, skipping empty ops and nodes without the COMPUTE flag, with a barrier after each node.

The **op dispatch table** is the giant `switch (tensor->op)` in `ggml_compute_forward()` (`ggml-cpu.c:1934`). Each case calls a function such as `ggml_compute_forward_mul_mat()`. Those functions split a node's work over threads with `params->ith` (thread index) and `params->nth` (thread count), and use `params->wdata` as scratch space.

Other backends implement the same idea differently: CUDA, Metal and Vulkan translate the graph into kernels. The graph is the common contract.

### 7. The graph allocator: memory reuse

Two allocators live in `ggml-alloc.c`.

**`ggml_tallocr`** is a bump allocator over one backend buffer (`ggml-alloc.c:59`). `ggml_tallocr_alloc()` takes the next aligned offset and attaches the tensor to it. Nothing is ever freed.

**`ggml_gallocr`** is the graph allocator. It is the interesting one. The idea: tensors live only between their creation and their last use, so their memory can be shared.

It keeps a hash table from tensor to `struct hash_node` (`ggml-alloc.c:474`) with three counters: `n_children` (users), `n_views` (live views) and `allocated`. Then `ggml_gallocr_alloc_graph_impl()` (`ggml-alloc.c:785`) walks the graph in order:

1. Count children and views for every tensor.
2. For each node, allocate its sources if needed, then allocate the node.
3. After the node is allocated, decrement `n_children` of each source. If a source has no children and no views left, free its memory block.

Allocation itself is `ggml_gallocr_allocate_node()` (`ggml-alloc.c:692`). Before taking new memory it tries **in-place reuse**: if the op is in the `ggml_op_can_inplace()` list (`ggml-alloc.c:22`, e.g. `ADD`, `MUL`, `RMS_NORM`, `SOFT_MAX`), if a source has the same layout, exactly one child and no views, and is not an output, the result takes the source's address. Then `ggml_gallocr_free_extra_space()` returns the unused tail if the result is smaller.

The actual address space comes from `ggml_dyn_tallocr` (`ggml-alloc.c:119`). It is a best-fit allocator with free blocks sorted by address, at most 256 free blocks per chunk (`MAX_FREE_BLOCKS`) and at most 16 chunks (`GGML_VBUFFER_MAX_CHUNKS`). A chunk is backed by one backend buffer. Several chunks are needed because a buffer type can have a maximum size, and one huge tensor may need its own chunk. The set of chunks is a `vbuffer` (`ggml-alloc.c:401`).

There are two phases:

- `ggml_gallocr_reserve_n()` measures a graph and allocates buffers big enough for it.
- `ggml_gallocr_alloc_graph()` reuses those buffers if the graph topology did not change (`ggml_gallocr_needs_realloc()`), else it re-reserves.

**Buffer types.** A `ggml_backend_buffer_type` describes a kind of memory: its alignment, its maximum size, how to allocate it, whether it is host memory. A `ggml_backend_buffer` is one allocation of that type. A buffer can have a usage: `ANY`, `WEIGHTS` or `COMPUTE` (`ggml-backend.h:51`). The scheduler's allocator has one buffer type per backend, so activations land on the right device.

### 8. The backend interface

Three levels, all in `ggml-backend-impl.h`:

| Level | Struct | Means |
|---|---|---|
| Library | `ggml_backend_reg` | One loaded backend library, with a name and a list of devices. |
| Hardware | `ggml_backend_device` | One device, e.g. `CUDA0` or `CPU`. It can create backends, buffer types and events. |
| Stream | `ggml_backend` | One execution stream. It computes graphs and copies tensors. |

Each is a struct with an `iface` vtable plus a `context` pointer. `ggml_backend_i` (`ggml-backend-impl.h:140`) has `get_name`, `free`, async tensor set/get, `synchronize`, graph plan functions, `graph_compute`, event record/wait and `graph_optimize`.

Buffers have their own vtable (`ggml_backend_buffer_i`, line 53): `get_base`, `init_tensor`, `set_tensor`, `get_tensor`, `cpy_tensor`, `clear`, `reset` and batched versions. A tensor is attached to a buffer through `tensor->buffer`. `ggml_backend_tensor_alloc()` (`ggml-backend.cpp:2856`) sets `tensor->buffer` and `tensor->data` to an address inside the buffer. `ggml_backend_view_init()` (`ggml-backend.cpp:2844`) does the same for a view, using `view_src->data + view_offs`.

The `ggml_backend_buffer_type` vtable (`ggml-backend-impl.h:17`) is what the allocator sees: `get_alignment`, `get_max_size`, `get_alloc_size` and `alloc_buffer`. Optional methods have defaults in `ggml-backend.cpp`, e.g. `get_max_size` defaults to `SIZE_MAX` (line 186).

### 9. The scheduler: one graph, many backends

`ggml_backend_sched` (`ggml-backend.cpp:1209`) decides which backend runs each node. The entry is `ggml_backend_sched_split_graph()` (`ggml-backend.cpp:1535`). It runs six passes:

1. **Assign from existing buffers.** For each node, `ggml_backend_sched_backend_id_from_cur()` looks at where its weights already are, and picks a backend that supports that buffer type and the op.
2. **Expand neighbours.** Walk up and down the node list and give adjacent unassigned nodes the same backend if it supports them. The CPU (lowest priority) is skipped during this expansion, so a GPU region stays together.
3. **Upgrade or best fit.** Nodes still unassigned get the backend with the most supported inputs. Assigned nodes can move up to a higher-priority backend with the same buffer type.
4. **Assign sources.** Every remaining source gets the backend of its destination, or of its `view_src`.
5. **Cut splits and add copies.** Walk the nodes. When the backend changes, close the current split and start a new one. If a source is on another backend, make a copy tensor for this split and rewrite `node->src[j]` to it.
6. **Collect graph inputs.** With pipeline parallelism, inputs are duplicated once per copy slot.

After splitting, `ggml_backend_sched_alloc_graph()` (`ggml-backend.cpp:2700`) runs the splitter and then `ggml_backend_sched_alloc_splits()`, which maps all tensors of all splits into the graph allocator's buffers. `ggml_backend_sched_compute_splits()` (`ggml-backend.cpp:2376`) then loops over splits: copy inputs to the split backend, call `graph_compute` on the split's graph view, and let events order the work.

The scheduler is also a pipeline engine. With `parallel = true`, `n_copies` is 4 (`GGML_SCHED_MAX_COPIES`), and the graph is computed on several streams with events, so a GPU split can overlap with a CPU split.

### 10. The registry: finding backends

`ggml_backend_registry` (`ggml-backend-reg.cpp:119`) is a singleton reached by `get_reg()` (line 299). It holds a vector of backend entries and a flat vector of devices.

There are two ways a backend gets in.

- **Built in.** The registry constructor calls `ggml_backend_cuda_reg()`, `ggml_backend_cpu_reg()` and so on, each guarded by a compile-time macro such as `GGML_USE_CUDA`. The CPU backend is registered last.
- **Dynamically loaded.** `load_backend()` (line 227) opens a shared library with `dl_load_library`, looks for the symbol `ggml_backend_init`, calls it, and checks `reg->api_version == GGML_BACKEND_API_VERSION` (currently 3). An optional `ggml_backend_score` symbol lets a library say whether it is useful on this machine.

`ggml_backend_load_all_from_path()` (line 578) tries a fixed list of names (`blas`, `cuda`, `hip`, `metal`, `vulkan`, `cpu`, ...) and then the path in `GGML_BACKEND_PATH`. For each name, `ggml_backend_load_best()` looks for files like `libggml-cuda-*.so` in the executable directory and the current directory, and picks the highest score.

Users then ask for a device by name or type: `ggml_backend_dev_by_name()`, `ggml_backend_dev_by_type()`, or `ggml_backend_init_best()` (line 389), which prefers GPU, then integrated GPU, then CPU.

### 11. Quantization: the type table and block layouts

`ggml_type` (`ggml.h:218`) lists 40+ numeric formats. For each one, `ggml.c` has an entry in `type_traits` (`ggml.c:641`) with:

- `type_name` (e.g. `"q4_0"`),
- `blck_size`: how many elements one block holds,
- `type_size`: how many bytes one block takes,
- `is_quantized`,
- `to_float` and `from_float_ref`: functions that convert a whole row.

`ggml_blck_size()`, `ggml_type_size()` and `ggml_row_size()` read this table. `ggml_row_size(type, ne)` is `type_size * ne / blck_size`.

The block **structs** are in `ggml-common.h`, not in a CPU-only header. The same file is compiled for C, C++, CUDA, HIP, Metal and SYCL, controlled by `GGML_COMMON_DECL_*` and `GGML_COMMON_IMPL_*` macros. Every layout has a `static_assert` on its size, so all backends agree on the byte layout.

Three families:

**Classic (32-element blocks).** `block_q4_0` (line 212) is `d` (one fp16 scale) plus 16 bytes of nibbles. 18 bytes for 32 weights = 4.5 bits per weight. Each byte packs two values: the first half of the block in the low nibble, the second half in the high nibble. `quantize_row_q4_0_ref()` (`ggml-quants.c:110`) finds the value of largest magnitude, sets `d = max / -8`, then rounds each `x/d` to a 4-bit integer. `block_q8_0` is `d` plus 32 int8 values, 34 bytes.

**K-quants (256-element super-blocks, `QK_K = 256`).** `block_q4_K` (`ggml-common.h:359`) has a super-block scale `d` and min `dmin`, 12 bytes of packed 6-bit sub-block scales and mins (`K_SCALE_SIZE`), and 128 bytes of 4-bit quants. 144 bytes for 256 weights = 4.5 bits per weight. `block_q6_K` is 210 bytes (6.5625 bpw) and `block_q2_K` is 84 bytes (2.625 bpw). The scales are quantized too, so they are stored as 6-bit or 8-bit values with a super-block scale.

**I-quants (importance-matrix quants).** These use codebooks. `block_iq2_xxs` (`ggml-common.h:417`) is 66 bytes for 256 weights (2.0625 bpw): a scale plus 8-bit grid indices. `block_iq1_s` is 50 bytes (1.5625 bpw). The grid tables are not constant data: `iq2xs_init_impl()` and `iq3xs_init_impl()` generate them at runtime, and `ggml_quantize_init()` (`ggml.c:8318`) calls them once under a lock.

Whole-matrix quantization goes through `ggml_quantize_chunk()` (`ggml.c:8358`). It computes the row offset, calls the matching `quantize_*` function from `ggml-quants.c`, and asserts that the number of bytes written equals `nrows * row_size`. Some types require an importance matrix, e.g. `IQ2_XXS` and `IQ1_S` (`ggml_quantize_requires_imatrix()`, line 8350).

### 12. `ggml-opt.cpp`, `ggml.cpp` and the threading helpers

`ggml-opt.cpp` is a small training framework on top of the graph. Its objects are `ggml_opt_dataset` (data and labels as two tensors) and `ggml_opt_context` (line 30). `ggml_opt_build()` (line 322) builds three graphs:

- `gf`: the forward graph, plus a loss node. Loss types are mean, sum, cross-entropy and mean squared error (`ggml_opt_loss_type`).
- `gb_grad`: a duplicate of `gf` extended with `ggml_build_backward_expand()`, with gradient accumulators.
- `gb_opt`: a duplicate of `gb_grad` extended with `ggml_opt_step_adamw()` or `ggml_opt_step_sgd()` for each parameter.

So one graph contains everything: forward, backward and the weight update. The optimizer parameters (learning rate, beta, epsilon, weight decay) are passed as a small input tensor. The public API is `ggml-opt.h`, and the training examples use it.

`ggml.cpp` has one job: it replaces the C++ terminate handler so that an uncaught exception prints a backtrace, unless `GGML_NO_BACKTRACE` is set.

The threading helpers are tiny. `ggml-threading.cpp` defines one `std::mutex`. `ggml_critical_section_start()` locks it and `ggml_critical_section_end()` unlocks it. It is used for one-time global setup: the first call of `ggml_init()` and the quantization table init/free. It is not a general thread pool. The compute thread pool is the `ggml_threadpool` in the CPU backend, configured by `ggml_threadpool_params` (`ggml.h:2916`).

## Key data structures

**`ggml_tensor`** (`ggml.h:521`):

| Field | Type | Meaning |
|---|---|---|
| `type` | `enum ggml_type` | Numeric format, e.g. `GGML_TYPE_F32`, `GGML_TYPE_Q4_K`. |
| `buffer` | `ggml_backend_buffer *` | Buffer that owns the data, or NULL. |
| `ne[4]` | `int64_t` | Number of elements per dimension. |
| `nb[4]` | `size_t` | Stride in bytes per dimension. |
| `op` | `enum ggml_op` | Operation that produced this tensor, `GGML_OP_NONE` for data. |
| `op_params[16]` | `int32_t` | Scalar arguments of the op (64 bytes). |
| `flags` | `int32_t` | INPUT, OUTPUT, PARAM, LOSS, COMPUTE bits. |
| `src[10]` | `ggml_tensor *` | Input tensors of the op (`GGML_MAX_SRC`). |
| `view_src` | `ggml_tensor *` | Base tensor if this is a view. |
| `view_offs` | `size_t` | Byte offset inside `view_src`. |
| `data` | `void *` | First byte of the data, or NULL. |
| `name[64]` | `char` | Debug name (`GGML_MAX_NAME`). |
| `extra` | `void *` | Backend-specific state, e.g. a CUDA graph node. |
| `padding[8]` | `char` | Keeps the size aligned. |

**`ggml_cgraph`** (`ggml-impl.h:384`):

| Field | Meaning |
|---|---|
| `size` | Capacity of the arrays. |
| `n_nodes`, `n_leafs` | Used entries. |
| `nodes[]` | Tensors to compute, in topological order. |
| `leafs[]` | Constant tensors (no op). |
| `grads[]`, `grad_accs[]` | Gradient and accumulator per hash slot (training only). |
| `use_counts[]` | Number of users per hash slot. |
| `visited_hash_set` | Tensor to slot hash table. |
| `order` | Left-to-right or right-to-left source visit order. |
| `uid` | Optional graph identity. |

**`ggml_context`** (`ggml.c:1000`): `mem_size`, `mem_buffer`, `mem_buffer_owned`, `no_alloc`, `n_objects`, `objects_begin`, `objects_end`, `compute_type`. Each object is a `ggml_object` (`ggml.c:983`): `offs`, `size`, `next`, `type`.

**Backend structs** (`ggml-backend-impl.h`): `ggml_backend_buffer_type` = `{ iface, device, context }`; `ggml_backend_buffer` = `{ iface, buft, context, size, usage }`; `ggml_backend` = `{ guid, iface, device, context }`; `ggml_backend_device` = `{ iface, reg, context }`; `ggml_backend_reg` = `{ api_version, iface, context }`.

**Allocator structs** (`ggml-alloc.c`): `hash_node` = `{ n_children, n_views, buffer_id, addr, allocated }`; `tensor_alloc` = `{ buffer_id, addr, size_max }`; `ggml_gallocr` = buffer types, buffer pool, hash table, saved node and leaf assignments.

**Quantization block examples** (`ggml-common.h`):

| Type | Block | Bytes per block | Elements | Bits per weight |
|---|---|---|---|---|
| Q4_0 | `block_q4_0` | 18 | 32 | 4.5 |
| Q8_0 | `block_q8_0` | 34 | 32 | 8.5 |
| Q2_K | `block_q2_K` | 84 | 256 | 2.625 |
| Q4_K | `block_q4_K` | 144 | 256 | 4.5 |
| Q6_K | `block_q6_K` | 210 | 256 | 6.5625 |
| IQ2_XXS | `block_iq2_xxs` | 66 | 256 | 2.0625 |
| IQ1_S | `block_iq1_s` | 50 | 256 | 1.5625 |

## Pseudocode

**Tensor creation** (simplified from `ggml_new_tensor_impl`, `ggml.c:1833`):

```c
// simplified
static struct ggml_tensor * ggml_new_tensor_impl(ctx, type, n_dims, ne, nb, view_src, view_offs) {
    if (view_src && view_src->view_src) {          // flatten view chains
        view_offs += view_src->view_offs;
        view_src   = view_src->view_src;
    }

    data_size = ggml_row_size(type, ne[0]);
    for (i = 1; i < n_dims; i++) data_size *= ne[i];

    data = view_src ? (char *) view_src->data + view_offs : NULL;
    obj_alloc_size = (view_src == NULL && !ctx->no_alloc) ? data_size : 0;

    obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_TENSOR, GGML_TENSOR_SIZE + obj_alloc_size);
    result = (struct ggml_tensor *) ((char *) ctx->mem_buffer + obj->offs);

    *result = (struct ggml_tensor) {
        .type = type, .buffer = NULL, .ne = {1,1,1,1}, .nb = {0},
        .op = GGML_OP_NONE, .flags = 0, .src = {NULL},
        .view_src = view_src, .view_offs = view_offs,
        .data = obj_alloc_size > 0 ? (void *)(result + 1) : data,
    };
    for (i = 0; i < n_dims; i++) result->ne[i] = ne[i];
    if (nb) {
        for (i = 0; i < GGML_MAX_DIMS; i++) result->nb[i] = nb[i];
    } else {
        result->nb[0] = ggml_type_size(type);
        result->nb[1] = result->nb[0] * (result->ne[0] / ggml_blck_size(type));
        for (i = 2; i < GGML_MAX_DIMS; i++) result->nb[i] = result->nb[i-1] * result->ne[i-1];
    }
    ctx->n_objects++;
    return result;
}
```

**Graph allocator** (simplified from `ggml_gallocr_alloc_graph_impl` and `ggml_gallocr_allocate_node`):

```c
// simplified
for (i = 0; i < graph->n_nodes; i++) {
    node = graph->nodes[i];

    // allocate parents first
    for (j = 0; j < GGML_MAX_SRC; j++) {
        parent = node->src[j];
        if (parent) allocate_node(parent, buffer_id);
    }
    allocate_node(node, buffer_id);

    // release parents whose last use was this node
    for (j = 0; j < GGML_MAX_SRC; j++) {
        parent = node->src[j];
        if (!parent) continue;
        hn = hash_get(parent);
        hn->n_children--;
        if (hn->n_children == 0 && hn->n_views == 0 && hn->allocated) {
            free_block(hn->addr, alloc_size(parent));
            hn->allocated = false;
        }
    }
}

allocate_node(node, buffer_id):
    if (already allocated or is a view) return;
    if (ggml_op_can_inplace(node->op)) {
        for each parent with same layout, 1 child, 0 views, not output:
            node->addr = parent->addr;      // reuse memory
            parent->allocated = false;
            free_extra_space(node, parent);
            return;
    }
    node->addr = dyn_tallocr_alloc(size(node));   // best fit
```

**Scheduler split** (simplified from pass 5 in `ggml_backend_sched_split_graph`):

```c
// simplified
split = &splits[0];
split->backend_id = backend_id(first non-view node);
split->i_start = 0;

for (i = 0; i < graph->n_nodes; i++) {
    node = graph->nodes[i];
    if (is_view_op(node->op)) continue;

    if (backend_id(node) != cur_backend_id || need_new_split(node)) {
        split->i_end = i;
        split = &splits[++i_split];
        split->backend_id = backend_id(node);
        split->i_start = i;
        cur_backend_id = split->backend_id;
    }

    for (j = 0; j < GGML_MAX_SRC; j++) {
        src = node->src[j];
        if (src && backend_id(src) != cur_backend_id &&
            !buffer_supported(sched, src, cur_backend_id)) {
            copy = dup_tensor_layout(sched->ctx, src);   // new tensor on this backend
            tensor_copy(src, cur_backend_id) = copy;
            split->inputs[split->n_inputs++] = src;
            node->src[j] = copy;                          // read the copy instead
        }
    }
}
split->i_end = graph->n_nodes;
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `GGML_MAX_DIMS` = 4 | `ggml.h:49` | Maximum tensor rank. |
| `GGML_MAX_SRC` = 10 | `ggml.h:51` | Maximum inputs per op. |
| `GGML_MAX_OP_PARAMS` = 64 | `ggml.h:53` | Bytes of scalar op parameters. |
| `GGML_MAX_NAME` = 64 | `ggml.h:56` | Tensor name length. |
| `GGML_MEM_ALIGN` = 16 | `ggml.h:70` | Alignment of objects in a context (4 on 32-bit, 8 on wasm). |
| `GGML_DEFAULT_GRAPH_SIZE` = 2048 | `ggml.h:60` | Capacity of `ggml_new_graph()`. |
| `GGML_MAX_N_THREADS` = 512 | `ggml.h:52` | Thread pool limit. |
| `GGML_QNT_VERSION` = 2 | `ggml.h:46` | Quantization format version. |
| `QK_K` = 256 | `ggml-common.h:98` | Super-block size of the K-quants and I-quants. |
| `MAX_FREE_BLOCKS` = 256 | `ggml-alloc.c:14` | Free blocks tracked per allocator chunk. |
| `GGML_VBUFFER_MAX_CHUNKS` = 16 | `ggml-alloc.c:94` | Maximum buffers behind one virtual buffer. |
| `GGML_SCHED_MAX_BACKENDS` = 16 | `ggml-backend.cpp:1180` | Backends per scheduler. |
| `GGML_SCHED_MAX_SPLIT_INPUTS` = 30 | `ggml-backend.cpp:1184` | Initial inputs per split (grows). |
| `GGML_SCHED_MAX_COPIES` = 4 | `ggml-backend.cpp:1188` | Pipeline-parallel copy slots. |
| `GGML_BACKEND_API_VERSION` = 3 | `ggml-backend-impl.h:11` | Version a dynamically loaded backend must report. |
| `GGML_ALLOCATOR_DEBUG` | `ggml-alloc.c:16` | Compile-time flag: logs every allocation. |
| `GGML_SCHED_DEBUG` | env var, `ggml-backend.cpp:2548` | Logs backend assignments and splits. |
| `GGML_SCHED_DEBUG_REALLOC` | env var, `ggml-backend.cpp:2555` | Logs why the scheduler reallocates. |
| `GGML_BACKEND_PATH` | env var, `ggml-backend-reg.cpp:603` | Loads one extra backend library by path. |
| `GGML_DISABLE_VULKAN` | env var, `ggml-backend-reg.cpp:138` | Skips the Vulkan backend. |
| `GGML_NO_BACKTRACE` | env var, `ggml.cpp:17` | Disables the backtrace on an uncaught exception. |

`GGML_MAX_PARAMS` (2048) is defined in `ggml.h:50`, but no use of it was found in the ggml sources at this commit.

## How it connects

The flow of a real llama.cpp step looks like this:

```mermaid
flowchart LR
    A["GGUF file"] --> B["gguf loader: ggml tensors in backend buffers"]
    B --> C["llama model: weights"]
    D["llama-graph: build_graph()"] --> E["ggml_cgraph"]
    C --> D
    E --> F["ggml_backend_sched_split_graph"]
    F --> G["ggml_gallocr_alloc_graph"]
    G --> H["per split: copy inputs"]
    H --> I["ggml_backend_graph_compute"]
    I --> J["CPU: ggml_compute_forward"]
    I --> K["CUDA, Metal, Vulkan: kernels"]
    J --> L["next token"]
    K --> L
```

- **GGUF loading** creates tensors in a context with `no_alloc = true`, then allocates one backend buffer for them (`ggml_backend_alloc_ctx_tensors_from_buft`). The buffer type decides whether weights sit in host memory or GPU memory.
- **`llama-graph`** builds the forward graph with ggml ops. The result is a `ggml_cgraph`.
- **The scheduler** splits that graph across the available backends. This is where `--n-gpu-layers` and similar options have their effect: nodes with weights on the GPU go to the GPU.
- **The graph allocator** places activations in the compute buffers.
- **The backends** compute. On the CPU this ends in the dispatch switch; on a GPU it ends in the backend's kernels.
- **Quantization** is used twice: by the model loader to interpret the weights, and by the quantization tool through `ggml_quantize_chunk()`.

Within ggml, the boundary is clean. `ggml.c` knows nothing about hardware; it only makes tensors and graphs. `ggml-backend.cpp` knows nothing about tensor math; it moves graphs and data between devices. The CPU backend knows nothing about scheduling; it just computes a graph it is given.

## Not confirmed

- I did not read the full implementation of every op or every backend. Op semantics come from the constructors and the CPU dispatch, not from GPU kernels.
- `ggml-backend-meta.cpp` is described from its header and the device-level functions only. The exact tensor-splitting logic of the meta backend was not traced line by line.
- I did not verify how each GPU backend implements `graph_optimize` or which ops each backend reports in `supports_op`.
- `ggml_backend_load_best()` scoring depends on each backend library's own `ggml_backend_score()` function. I did not read those functions.
- The `ggml-opt.cpp` training loop (`ggml_opt_train`, evaluation) is described from `ggml_opt_build()` and the context struct only.
- `GGML_MAX_PARAMS` has no use in the ggml sources at this commit. I could not confirm whether it is still needed.
- Exact bit-level packing of I-quant codebooks was not verified. Only the block sizes and the `static_assert`s in `ggml-common.h` were checked.
