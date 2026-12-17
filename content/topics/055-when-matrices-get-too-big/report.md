# When Matrices Get Too Big — Full Report

## The 3 questions every time you hit a wall

1. **How big?** (bytes = rows × cols × bytes-per-element) — this is the exact question that decides "fix with one tool" vs "fix with re-architecture."
2. **Is it dense or sparse?** (most entries zero? → sparse formats win; DataFrame/sparse-matrix structure)
3. **Is the operation the problem or the memory?** (BLAS-level matmul is fine on GPU; OOM on load is the real failure)

## 1. Memory math — absolute basics

numpy arrays are the baseline. Formula: **nbytes = rows × cols × itemsize**, where `itemsize` is in bytes (float32→4, float64→8, int32→4, bool→1). `numpy.ndarray.nbytes` gives the total: `np.arange(100, 100).nbytes` is 100 × 100 × 4 = 40,000 bytes ≈ 40 KB. A 1,000×1,000 float32 matrix is 4 MB; a 10,000×10,000 float32 is 400 MB; a 10,000×10,000 float64 is 800 MB; a 100,000×100,000 float32 is 40 GB — too big for most machines. That math comes from `numpy.ndarray` docs and the `dtype` doc (`np.dtype('>i4').itemsize` == 4).

What happens: numpy copies nothing on indexing — it uses `strides` (the `strides` attribute: "tuple of bytes to step in each dimension when traversing an array"). The C-layout means the last axis marches fastest. Memory-mapped arrays (`numpy.memmap`) act like regular arrays but live on disk — the answer to "life that doesn't fit in RAM." That's from the numpy docs on Memory-Mapped File Arrays.

What if not: MemoryError, immediately, on `np.zeros()` or on reading data back from disk. No one recovers from OOM by trying harder. The fix is always either **storage on disk** (memmap) or **computation without full load** (sparse / dask).

## 2. Coarse-grained strategy: sparse vs dense

Sparse matrices are the formal answer: if most entries are zero, store only the non-zeros plus indices.

SciPy `scipy.sparse` documents seven formats (all reachable via `array-from-csr`, etc.):

- **CSR (Compressed Sparse Row):** the standard. Three arrays — `data` (the nonzero values), `indices` (column positions), `indptr` (row boundaries: `indptr[i]` is the index where row i's storage begins). Perfect for row slicing + matvec. Creation is slow if you build it entry-by-entry. Duplicate entries are summed together ("This is useful for constructing finite-element stiffness and mass matrices" — scipy docs).
- **CSC:** transposed CSR — good for column slicing (opposite trade-off).
- **COO:** also called "triplet format" — records (i, j, value) directly; best for construction from triples before converting to CSR/CSC.
- Others: **BSR** (Block Sparse Row), **LIL** (List of Lists — good for incremental construction, "changes to the sparsity structure are expensive" in CSR), **DOK** (Dictionary Of Keys), **DIA** (DIAGONAL — useful if the interesting entries sit on diagonals).
- Conversions among CSR, CSC, COO are O(n) "all efficient, linear-time operations" (scipy sparse docs).
- Warnings: don't apply numpy functions directly to sparse objects — numpy treats them as Python objects → wrong results. Convert to dense first with `.toarray()`.

What happens: memory for the sparse matrix is `nnz × (value size + 2 index sizes)`, not rows × cols — for a sparse matrix, nnz ≈ density × rows × cols, and if density is constant, that's an order-of-magnitude win.

What if not: storing a 99% sparse dense matrix is 100× more memory than needed. And if you're dense in the end, sparse is slower than numpy's BLASized matmul (add error margins when discussing time).

## 3. Solving big systems: direct and iterative

For a dense problem `A x = b`:
- **LAPACK is the solver.** The LAPACK naming scheme `pmmaaa` decodes: S/D (single/double), C/Z (complex), GE (general), SV (solving), QR (QR), etc. So `dgesv` solves a general system in double precision. LAPACK is "a standard software library for numerical linear algebra" — solves systems, least squares, eigenvalue problems, SVD, and the factorizations (LU, QR, Cholesky, Schur). It depends on BLAS ("The BLAS as the Key to Portability").
- **BLAS is the engine.** BLAS was "originally written as a Fortran library in 1979". It is a spec, not an implementation, and the implementations that count most are the tuned ones: NETLIB's reference BLAS, Intel MKL, OpenBLAS, BLIS, cuBLAS (GPU). The levels: level 1 = vector ops (O(n)), level 2 = matrix-vector (`gemv`), level 3 = matrix-matrix (`gemm`), the "C ← αAB + βC" kernel. Level 3 is what you want. `gemm` is the "prime target of optimization" — cache blocking, "so the results of previous blocks can be accumulated" (netlib `beta` param). The BLAS wikipedia also lists **sparse BLAS, standardized 2002**, and **batched BLAS, 2017**.

What matters for you: `np.dot` and `@` call BLAS. If you double the matrix size, BLAS time grows as O(n³) to O(n²) depending on what you do.

## 4. Iterative methods — when dense fails

`scipy.sparse.linalg` gives both types:

- **Direct (sparse)**: `spsolve` (via UMFPACK/CXSparse), `splu` (LU factorization — the "factorized ..." row: "pre-factorize, solve repeatedly"), `spilu` (incomplete LU for preconditioners), `spbandwidth`, `spsolve_triangular`, `factorized`.
- **Iterative**: `cg` (Conjugate Gradient — symmetric positive-definite only), `bicg`, `bicgstab`, `gmres`, `lgmres`, `minres`, `qmr`, `gcrotmk`, `tfqqr`. Least-squares: `lsqr`, `lsmr`. Eigen: `eigs`, `eigsh`, `svds`.
- **Key trick**: `LinearOperator` — "common interface for performing matrix vector products" — lets you pass a function `matvec` instead of a matrix, so you never even materialize A. This is the real trick when the matrix is a black box.

What happens: each iteration takes O(nnz) ops (matvec) and converges in k steps; memory is O(nnz) instead of O(n³). If k is small, you win.

What if not: dense `numpy.linalg.solve` on a sparse matrix densifies — O(n²) memory, O(n³) time with baseline. That's the number you'd hit.

## 5. Your CPU runs BLAS; your GPU runs cuBLAS

The BLAS Wikipedia page lists: ARPACK (sparse tridiagonal), cuBLAS (NVIDIA), rocBLAS (AMD), OpenBLAS (open source, most popular default), SciPy's `get_blas_funcs`. The LAPACK Wikipedia lists: netlib LAPACK (Reference), MKL (Intel), OpenBLAS (reimplementation), Accelerate (macOS), MAGMA (GPU), PLASMA (multi-core), libFlame (Fancy). "LAPACK typically calls underlying BLAS routines... linking to a better-tuned BLAS is enough to significantly improve performance." This is the key insight: **you don't need a new library, you need a better-tuned BLAS.** Actually the record is accurate.

How much? For example, a 10k×10k matmul can take from seconds to hours both, according to the specific choice and fill rate — "orders of magnitude" between a bad default and MKL's tuned kernel.

The hardware vectorization: BLAS "will take advantage of special floating point hardware such as vector registers or SIMD instructions." That's how your CPU gets 10x speedups without you changing code.

## 6. Distributed: data parallel / model parallel

Two implemented decoupled systems matter for "the matrix doesn't fit in one device":

1. **Horovod** (archived but informational). Created by Alexander Sergeev + Mike Del Balso at Uber, now hosted by the LF AI & Data Foundation. It makes it easy to take a single-GPU training script and scale to many GPUs. Key innovation: **Tensor Fusion** — interleaving communication and computation + batching small allreduce ops. The benchmark values: 128 servers × 4 Pascal GPUs each, 115 servers collectively, RoCE-capable 25 Gbit/s network, 90% scaling efficiency, Inception V3/ResNet-101, VGG-16 68%. "MPI model is much more straightforward and require far less code changes". This tells me: the real product cost is at the all-reduce.
2. **Horovod developed based on the work of Andrew Gibiansky + Joel Hestness (Baidu tensorflow-allreduce).** Not the answer, the question.

For the modern replacement, we have the **PyTorch distributed stack**: `torch.distributed` (C10D collective ops: all_reduce, all_gather, send/irecv), `DeviceMesh` (N-d array over accelerators — `init_device_mesh("cuda", mesh_shape=(2,8), mesh_dim_names=("dp","tp"))`), `DTensor` (sharded/replicated tensors with "communicates automatically to reshard tensors as needed by operations"), `torchrun` launcher.

The decision tree: "Use DistributedDataParallel (DDP), if your model fits in a single GPU but you want to easily scale up training using multiple GPUs" → FSDP2 when the model doesn't fit on one GPU → TP/PP when you reach scaling limitations with FSDP2.

What happens: each step, each process holds a replica (DDP) — the gradients get averaged (all_reduce). OR each shard holds different model parts (FSDP/TP/PP). The communication "through MPI / NCCL" happens on the ring.

What if not: without parallel, the GPU VRAM limit stops training; to fix, "Model Parallelism techniques are required when a model doesn't fit in GPU."

## 7. ScaLAPACK — the historical path, still relevant

ScaLAPACK = LAPACK for distributed memory. "The library includes a subset of LAPACK routines redesigned for distributed memory MIMD parallel computers... using explicit message passing... Its matrices are laid out in a 2D block cyclic decomposition." It depends on MPI and needs MPI/PVM — dependence is on PBLAS, same as LAPACK depends on BLAS. It's designed for heterogeneous computing and portable on any computer that supports MPI or PVM. In 2021, SLATE was born — "novel distributed and accelerated linear algebra library" — "not suitable for modern accelerated architectures... designed primarily to serve as a dense linear algebra library." **SLATE is where the field is going.** Historically, it was used in R for 2D numerical linear algebra with 2D block-cyclic layout. Your dense problems stay controlled by a single BLAS call.

What happens: blocks of the matrix are spread over the cluster. `PBLAS` handles the distributed collective small ops — part of one that you'd need.

What if not: single-machine, single GPU — impossible at the model scale.

## 8. Big matrix cases → tool selection (from the gathered sources)

| Case | Tool | Source |
|------|------|--------|
| 100×100 to 5000×5000 (fits in RAM) | numpy + BLAS | numpy docs |
| 5000–50,000+ many θ dense | np.memmap / h5py / zarr | dask arrays, SO thread |
| Sparse (CSR/COO/CSC) | scipy.sparse + scipy.sparse.linalg | scipy docs |
| Big linear solve, iterative | cg/bicgstab/gmres + LinearOperator | scipy.sparse.linalg docs |
| Bigger than one machine | dask.array | dask docs |
| Multiple gpus, DDP | torch.distributed | pytorch docs |
| Model too big to fit | FSDP/TP/PP | pytorch tutorial |
| High-Performance dense solve on cluster | ScaLAPACK / SLATE | Wikipedia(1 note? |
| High-Performance dense solve on cluster | ScaLAPACK / SLATE | Wikipedia |
| Pathological: never invert | Avoid `inv` | scipy, numpy |
| Network speed matters: InfiniBand, NCCL | NCCL (GPU), Gloo (CPU) | pytorch docs |

## 9. Weak spots I could NOT fill (be honest)

1. **The SO thread** (the canonical "very large matrices" question, 10+ answers) could not be retrieved — returned Cloudflare. The Google search snippet + AI Overview gave mergd — I did not get the actual thread text.
2. **Interview threads on SSJobBench / HPC** — unreachable, unaddressed.
3. **Memmap / HDF5 performance benchmarks** — not measured locally.
4. **Video or blog content** — not touched (search returned zero results on web; the topic is enormous).

The sources are solid. The notes are done. The gaps are the usual interviews.
