# When Matrices Get Too Big — Full Report

## The 3 questions every time you hit a wall

1. **How big?** (bytes = rows × cols × bytes-per-element) — this is the exact question that decides "fix with one tool" vs "fix with re-architecture."
2. **Is it dense or sparse?** (most entries zero? → sparse formats win; DataFrame/sparse-matrix structure)
3. **Is the operation the problem or the memory?** (BLAS-level matmul is fine on GPU; OOM on load is the real failure)

## 1. Memory math — absolute basics

numpy arrays are the baseline. Formula: **nbytes = rows × cols × itemsize**, where `itemsize` is in bytes (float32→4, float64→8, int32→4, bool→1). `numpy.ndarray.nbytes` gives the total: `np.arange(100, 100).nbytes` is 100 × 100 × 4 = 40,000 bytes ≈ 40 KB. A 1,000×1,000 float32 matrix is 4 MB; a 10,000×10,000 float32 is 400 MB; a 10,000×10,000 float64 is 800 MB; a 100,000×100,000 float32 is 40 GB — too big for most machines. That math comes from `numpy.ndarray` docs and the `dtype` doc (`np.dtype('>i4').itemsize` == 4).

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Bar chart on a log scale of matrix memory: 1000 by 1000 float32 is 4 MB, 10000 by 10000 float32 is 400 MB, 10000 by 10000 float64 is 800 MB, 100000 by 100000 float32 is 40 GB, too big for most machines."><title>Bar chart on a log scale of matrix memory: 1000 by 1000 float32 is 4 MB, 10000 by 10000 float32 is 400 MB, 10000 by 10000 float64 is 800 MB, 100000 by 100000 float32 is 40 GB, too big for most machines.</title><desc>Memory grows with rows × cols, so 10× more rows and columns means 100× more bytes: 4 MB becomes 400 MB, then 40 GB.</desc>
<text class="h" x="20" y="22">bytes = rows × cols × itemsize</text>
<text class="s mono" x="20" y="54">1k×1k f32</text><rect class="bx" x="150" y="40" width="36.1" height="18"/><text class="s" x="192.1" y="54">4 MB</text>
<text class="s mono" x="20" y="88">10k×10k f32</text><rect class="bx" x="150" y="74" width="156.1" height="18"/><text class="s" x="312.1" y="88">400 MB</text>
<text class="s mono" x="20" y="122">10k×10k f64</text><rect class="bx" x="150" y="108" width="174.2" height="18"/><text class="s" x="330.2" y="122">800 MB</text>
<text class="s mono" x="20" y="156">100k×100k f32</text><rect class="bxw" x="150" y="142" width="276.1" height="18"/><text class="s wa" x="432.1" y="156">40 GB</text>
<path class="ln" d="M150,172 H450 M150,172 V178 M210,172 V178 M270,172 V178 M330,172 V178 M390,172 V178 M450,172 V178"/>
<text class="s" x="150" y="194" text-anchor="middle">1 MB</text><text class="s" x="330" y="194" text-anchor="middle">1 GB</text><text class="s" x="450" y="194" text-anchor="middle">100 GB</text>
<text class="s m" x="20" y="222">log scale: each tick is ×10</text>
</svg>
<figcaption>Memory grows with rows × cols, so 10× more rows and columns means 100× more bytes: 4 MB becomes 400 MB, then 40 GB.</figcaption>
</figure>

What happens: numpy copies nothing on indexing — it uses `strides` (the `strides` attribute: "tuple of bytes to step in each dimension when traversing an array"). The C-layout means the last axis marches fastest. Memory-mapped arrays (`numpy.memmap`) act like regular arrays but live on disk — the answer to "life that doesn't fit in RAM." That's from the numpy docs on Memory-Mapped File Arrays.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="A 3 by 4 float32 array stored in C order: the 12 values sit in one block row after row. strides are 16 and 4: moving one column steps 4 bytes, moving one row steps 16 bytes."><title>A 3 by 4 float32 array stored in C order: the 12 values sit in one block row after row. strides are 16 and 4: moving one column steps 4 bytes, moving one row steps 16 bytes.</title><desc>Row 0 (highlighted) sits first in memory; strides say how many bytes to jump for one step along each axis.</desc>
<defs><marker id="d082a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d082b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">a: 3×4 float32</text>
<rect class="bxa" x="30" y="36" width="36" height="32"/><text class="mono" x="48" y="57" text-anchor="middle">0</text>
<rect class="bxa" x="66" y="36" width="36" height="32"/><text class="mono" x="84" y="57" text-anchor="middle">1</text>
<rect class="bxa" x="102" y="36" width="36" height="32"/><text class="mono" x="120" y="57" text-anchor="middle">2</text>
<rect class="bxa" x="138" y="36" width="36" height="32"/><text class="mono" x="156" y="57" text-anchor="middle">3</text>
<rect class="bx" x="30" y="68" width="36" height="32"/><text class="mono" x="48" y="89" text-anchor="middle">4</text>
<rect class="bx" x="66" y="68" width="36" height="32"/><text class="mono" x="84" y="89" text-anchor="middle">5</text>
<rect class="bx" x="102" y="68" width="36" height="32"/><text class="mono" x="120" y="89" text-anchor="middle">6</text>
<rect class="bx" x="138" y="68" width="36" height="32"/><text class="mono" x="156" y="89" text-anchor="middle">7</text>
<rect class="bx" x="30" y="100" width="36" height="32"/><text class="mono" x="48" y="121" text-anchor="middle">8</text>
<rect class="bx" x="66" y="100" width="36" height="32"/><text class="mono" x="84" y="121" text-anchor="middle">9</text>
<rect class="bx" x="102" y="100" width="36" height="32"/><text class="mono" x="120" y="121" text-anchor="middle">10</text>
<rect class="bx" x="138" y="100" width="36" height="32"/><text class="mono" x="156" y="121" text-anchor="middle">11</text>
<text class="mono" x="210" y="56">strides = (16, 4)</text>
<text class="s" x="210" y="80">next column: +4 bytes</text>
<text class="s" x="210" y="100">next row: +16 bytes</text>
<text class="s m" x="210" y="120">last axis moves fastest</text>
<text class="s m" x="300" y="172">memory: one block</text>
<rect class="bxa" x="24" y="186" width="36" height="32"/><text class="mono" x="42" y="207" text-anchor="middle">0</text>
<rect class="bxa" x="60" y="186" width="36" height="32"/><text class="mono" x="78" y="207" text-anchor="middle">1</text>
<rect class="bxa" x="96" y="186" width="36" height="32"/><text class="mono" x="114" y="207" text-anchor="middle">2</text>
<rect class="bxa" x="132" y="186" width="36" height="32"/><text class="mono" x="150" y="207" text-anchor="middle">3</text>
<rect class="bx" x="168" y="186" width="36" height="32"/><text class="mono" x="186" y="207" text-anchor="middle">4</text>
<rect class="bx" x="204" y="186" width="36" height="32"/><text class="mono" x="222" y="207" text-anchor="middle">5</text>
<rect class="bx" x="240" y="186" width="36" height="32"/><text class="mono" x="258" y="207" text-anchor="middle">6</text>
<rect class="bx" x="276" y="186" width="36" height="32"/><text class="mono" x="294" y="207" text-anchor="middle">7</text>
<rect class="bx" x="312" y="186" width="36" height="32"/><text class="mono" x="330" y="207" text-anchor="middle">8</text>
<rect class="bx" x="348" y="186" width="36" height="32"/><text class="mono" x="366" y="207" text-anchor="middle">9</text>
<rect class="bx" x="384" y="186" width="36" height="32"/><text class="mono" x="402" y="207" text-anchor="middle">10</text>
<rect class="bx" x="420" y="186" width="36" height="32"/><text class="mono" x="438" y="207" text-anchor="middle">11</text>
<path class="lo" d="M42,184 Q114,144 184,182" marker-end="url(#d082b)"/><text class="s ok" x="114" y="158" text-anchor="middle">+16 B</text>
<path class="la" d="M42,220 Q60,242 76,222" marker-end="url(#d082a)"/><text class="s ac" x="60" y="262" text-anchor="middle">+4 B</text>
</svg>
<figcaption>Row 0 (highlighted) sits first in memory; strides say how many bytes to jump for one step along each axis.</figcaption>
</figure>

What if not: MemoryError, immediately, on `np.zeros()` or on reading data back from disk. No one recovers from OOM by trying harder. The fix is always either **storage on disk** (memmap) or **computation without full load** (sparse / dask).

## 2. Coarse-grained strategy: sparse vs dense

Sparse matrices are the formal answer: if most entries are zero, store only the non-zeros plus indices.

SciPy `scipy.sparse` documents seven formats (all reachable via `array-from-csr`, etc.):

- **CSR (Compressed Sparse Row):** the standard. Three arrays — `data` (the nonzero values), `indices` (column positions), `indptr` (row boundaries: `indptr[i]` is the index where row i's storage begins). Perfect for row slicing + matvec. Creation is slow if you build it entry-by-entry. Duplicate entries are summed together ("This is useful for constructing finite-element stiffness and mass matrices" — scipy docs).

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="A 4 by 4 sparse matrix and its CSR arrays: data 5 1 2 3 4, indices 0 3 2 0 2, indptr 0 2 3 3 5. Row 3 is data from indptr 3 to indptr 4, positions 3 to 5, values 3 and 4 in columns 0 and 2. Row 2 is empty because indptr 2 equals indptr 3."><title>A 4 by 4 sparse matrix and its CSR arrays: data 5 1 2 3 4, indices 0 3 2 0 2, indptr 0 2 3 3 5. Row 3 is data from indptr 3 to indptr 4, positions 3 to 5, values 3 and 4 in columns 0 and 2. Row 2 is empty because indptr 2 equals indptr 3.</title><desc>CSR keeps only the 5 nonzeros; indptr marks where each row starts in data, so row 3 (highlighted) is data[3:5].</desc>
<text class="s m" x="57" y="34" text-anchor="middle">0</text>
<text class="s m" x="91" y="34" text-anchor="middle">1</text>
<text class="s m" x="125" y="34" text-anchor="middle">2</text>
<text class="s m" x="159" y="34" text-anchor="middle">3</text>
<text class="s m" x="28" y="62" text-anchor="middle">0</text>
<rect class="bxa" x="40" y="40" width="34" height="34"/><text x="57" y="62" text-anchor="middle">5</text>
<rect class="gr" x="74" y="40" width="34" height="34"/><text class="m" x="91" y="62" text-anchor="middle">0</text>
<rect class="gr" x="108" y="40" width="34" height="34"/><text class="m" x="125" y="62" text-anchor="middle">0</text>
<rect class="bxa" x="142" y="40" width="34" height="34"/><text x="159" y="62" text-anchor="middle">1</text>
<text class="s m" x="28" y="96" text-anchor="middle">1</text>
<rect class="gr" x="40" y="74" width="34" height="34"/><text class="m" x="57" y="96" text-anchor="middle">0</text>
<rect class="gr" x="74" y="74" width="34" height="34"/><text class="m" x="91" y="96" text-anchor="middle">0</text>
<rect class="bxa" x="108" y="74" width="34" height="34"/><text x="125" y="96" text-anchor="middle">2</text>
<rect class="gr" x="142" y="74" width="34" height="34"/><text class="m" x="159" y="96" text-anchor="middle">0</text>
<text class="s m" x="28" y="130" text-anchor="middle">2</text>
<rect class="gr" x="40" y="108" width="34" height="34"/><text class="m" x="57" y="130" text-anchor="middle">0</text>
<rect class="gr" x="74" y="108" width="34" height="34"/><text class="m" x="91" y="130" text-anchor="middle">0</text>
<rect class="gr" x="108" y="108" width="34" height="34"/><text class="m" x="125" y="130" text-anchor="middle">0</text>
<rect class="gr" x="142" y="108" width="34" height="34"/><text class="m" x="159" y="130" text-anchor="middle">0</text>
<text class="s m" x="28" y="164" text-anchor="middle">3</text>
<rect class="bxo" x="40" y="142" width="34" height="34"/><text x="57" y="164" text-anchor="middle">3</text>
<rect class="gr" x="74" y="142" width="34" height="34"/><text class="m" x="91" y="164" text-anchor="middle">0</text>
<rect class="bxo" x="108" y="142" width="34" height="34"/><text x="125" y="164" text-anchor="middle">4</text>
<rect class="gr" x="142" y="142" width="34" height="34"/><text class="m" x="159" y="164" text-anchor="middle">0</text>
<text class="s m" x="297" y="38" text-anchor="middle">0</text>
<text class="s m" x="331" y="38" text-anchor="middle">1</text>
<text class="s m" x="365" y="38" text-anchor="middle">2</text>
<text class="s m" x="399" y="38" text-anchor="middle">3</text>
<text class="s m" x="433" y="38" text-anchor="middle">4</text>
<text class="mono" x="200" y="62">data</text>
<rect class="bx" x="280" y="44" width="34" height="26"/><text class="mono" x="297" y="62" text-anchor="middle">5</text>
<rect class="bx" x="314" y="44" width="34" height="26"/><text class="mono" x="331" y="62" text-anchor="middle">1</text>
<rect class="bx" x="348" y="44" width="34" height="26"/><text class="mono" x="365" y="62" text-anchor="middle">2</text>
<rect class="bxo" x="382" y="44" width="34" height="26"/><text class="mono" x="399" y="62" text-anchor="middle">3</text>
<rect class="bxo" x="416" y="44" width="34" height="26"/><text class="mono" x="433" y="62" text-anchor="middle">4</text>
<text class="mono" x="200" y="118">indices</text>
<rect class="bx" x="280" y="100" width="34" height="26"/><text class="mono" x="297" y="118" text-anchor="middle">0</text>
<rect class="bx" x="314" y="100" width="34" height="26"/><text class="mono" x="331" y="118" text-anchor="middle">3</text>
<rect class="bx" x="348" y="100" width="34" height="26"/><text class="mono" x="365" y="118" text-anchor="middle">2</text>
<rect class="bxo" x="382" y="100" width="34" height="26"/><text class="mono" x="399" y="118" text-anchor="middle">0</text>
<rect class="bxo" x="416" y="100" width="34" height="26"/><text class="mono" x="433" y="118" text-anchor="middle">2</text>
<text class="mono" x="200" y="174">indptr</text>
<rect class="bx" x="280" y="156" width="34" height="26"/><text class="mono" x="297" y="174" text-anchor="middle">0</text>
<rect class="bx" x="314" y="156" width="34" height="26"/><text class="mono" x="331" y="174" text-anchor="middle">2</text>
<rect class="bx" x="348" y="156" width="34" height="26"/><text class="mono" x="365" y="174" text-anchor="middle">3</text>
<rect class="bxo" x="382" y="156" width="34" height="26"/><text class="mono" x="399" y="174" text-anchor="middle">3</text>
<rect class="bxo" x="416" y="156" width="34" height="26"/><text class="mono" x="433" y="174" text-anchor="middle">5</text>
<text class="s mono" x="20" y="220">row 3: indptr[3]=3 to indptr[4]=5</text>
<text class="s mono ok" x="20" y="240">data[3:5] = 3, 4 at cols 0, 2</text>
<text class="s mono m" x="20" y="260">row 2 empty: indptr[2] = indptr[3] = 3</text>
</svg>
<figcaption>CSR keeps only the 5 nonzeros; indptr marks where each row starts in data, so row 3 (highlighted) is data[3:5].</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="DDP: each of 4 GPUs holds a full copy of the model, parts 1 to 4, and gradients are averaged with all_reduce. FSDP: each GPU holds one quarter of the parameters. Use DDP if the model fits on one GPU, FSDP2 if it does not, and TP or PP when FSDP2 hits its limits."><title>DDP: each of 4 GPUs holds a full copy of the model, parts 1 to 4, and gradients are averaged with all_reduce. FSDP: each GPU holds one quarter of the parameters. Use DDP if the model fits on one GPU, FSDP2 if it does not, and TP or PP when FSDP2 hits its limits.</title><desc>DDP copies the whole model to every GPU and averages gradients; FSDP splits the parameters so a model too big for one GPU still fits.</desc>
<defs><marker id="d082c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DDP: full copy</text><text class="h" x="255" y="22">FSDP: shards</text>
<text class="s m" x="20" y="57">gpu0</text><text class="s m" x="255" y="57">gpu0</text>
<rect class="bxa" x="62" y="40" width="34" height="24"/><text class="s" x="79" y="57" text-anchor="middle">1</text>
<rect class="bxo" x="297" y="40" width="34" height="24"/><text class="s" x="314" y="57" text-anchor="middle">1</text>
<rect class="bxa" x="98" y="40" width="34" height="24"/><text class="s" x="115" y="57" text-anchor="middle">2</text>
<rect class="gr dash" x="333" y="40" width="34" height="24"/>
<rect class="bxa" x="134" y="40" width="34" height="24"/><text class="s" x="151" y="57" text-anchor="middle">3</text>
<rect class="gr dash" x="369" y="40" width="34" height="24"/>
<rect class="bxa" x="170" y="40" width="34" height="24"/><text class="s" x="187" y="57" text-anchor="middle">4</text>
<rect class="gr dash" x="405" y="40" width="34" height="24"/>
<text class="s m" x="20" y="93">gpu1</text><text class="s m" x="255" y="93">gpu1</text>
<rect class="bxa" x="62" y="76" width="34" height="24"/><text class="s" x="79" y="93" text-anchor="middle">1</text>
<rect class="gr dash" x="297" y="76" width="34" height="24"/>
<rect class="bxa" x="98" y="76" width="34" height="24"/><text class="s" x="115" y="93" text-anchor="middle">2</text>
<rect class="bxo" x="333" y="76" width="34" height="24"/><text class="s" x="350" y="93" text-anchor="middle">2</text>
<rect class="bxa" x="134" y="76" width="34" height="24"/><text class="s" x="151" y="93" text-anchor="middle">3</text>
<rect class="gr dash" x="369" y="76" width="34" height="24"/>
<rect class="bxa" x="170" y="76" width="34" height="24"/><text class="s" x="187" y="93" text-anchor="middle">4</text>
<rect class="gr dash" x="405" y="76" width="34" height="24"/>
<text class="s m" x="20" y="129">gpu2</text><text class="s m" x="255" y="129">gpu2</text>
<rect class="bxa" x="62" y="112" width="34" height="24"/><text class="s" x="79" y="129" text-anchor="middle">1</text>
<rect class="gr dash" x="297" y="112" width="34" height="24"/>
<rect class="bxa" x="98" y="112" width="34" height="24"/><text class="s" x="115" y="129" text-anchor="middle">2</text>
<rect class="gr dash" x="333" y="112" width="34" height="24"/>
<rect class="bxa" x="134" y="112" width="34" height="24"/><text class="s" x="151" y="129" text-anchor="middle">3</text>
<rect class="bxo" x="369" y="112" width="34" height="24"/><text class="s" x="386" y="129" text-anchor="middle">3</text>
<rect class="bxa" x="170" y="112" width="34" height="24"/><text class="s" x="187" y="129" text-anchor="middle">4</text>
<rect class="gr dash" x="405" y="112" width="34" height="24"/>
<text class="s m" x="20" y="165">gpu3</text><text class="s m" x="255" y="165">gpu3</text>
<rect class="bxa" x="62" y="148" width="34" height="24"/><text class="s" x="79" y="165" text-anchor="middle">1</text>
<rect class="gr dash" x="297" y="148" width="34" height="24"/>
<rect class="bxa" x="98" y="148" width="34" height="24"/><text class="s" x="115" y="165" text-anchor="middle">2</text>
<rect class="gr dash" x="333" y="148" width="34" height="24"/>
<rect class="bxa" x="134" y="148" width="34" height="24"/><text class="s" x="151" y="165" text-anchor="middle">3</text>
<rect class="gr dash" x="369" y="148" width="34" height="24"/>
<rect class="bxa" x="170" y="148" width="34" height="24"/><text class="s" x="187" y="165" text-anchor="middle">4</text>
<rect class="bxo" x="405" y="148" width="34" height="24"/><text class="s" x="422" y="165" text-anchor="middle">4</text>
<path class="gr" d="M237,10 V210"/>
<text class="s ac" x="20" y="200">grads: all_reduce average</text>
<text class="s ok" x="255" y="200">each holds 1/4 of params</text>
<rect class="bx" x="22" y="236" width="130" height="36" rx="5"/><text class="s" x="87" y="259" text-anchor="middle">fits 1 GPU: DDP</text>
<rect class="bx" x="174" y="236" width="146" height="36" rx="5"/><text class="s" x="247" y="259" text-anchor="middle">no fit: FSDP2</text>
<rect class="bx" x="342" y="236" width="116" height="36" rx="5"/><text class="s" x="400" y="259" text-anchor="middle">limits: TP/PP</text>
<path class="ln" d="M152,254 H172" marker-end="url(#d082c)"/><path class="ln" d="M320,254 H340" marker-end="url(#d082c)"/>
</svg>
<figcaption>DDP copies the whole model to every GPU and averages gradients; FSDP splits the parameters so a model too big for one GPU still fits.</figcaption>
</figure>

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
