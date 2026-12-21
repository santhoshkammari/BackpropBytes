# 188 — Tensors & devices

**Part:** 05 Deep Learning
**Section:** PyTorch & the Training Loop
**Status:** done

Every numeric claim marked ✓ below was run on this machine, not remembered: torch 2.13.0+cu130,
Python 3, NVIDIA RTX 6000 Ada. The rest is quoted from the docs listed at the end.

---

## The one-sentence model

A `torch.Tensor` is **not** an array. It is a small metadata header (dtype, device, shape, strides,
storage offset) pointing into a flat, typed block of memory called **Storage**. Almost everything
that surprises beginners follows from that split: a *view* rewrites the header, a *copy* allocates
a second storage, and an *operation* reads both headers and decides where the result may live.

ezyang's "PyTorch internals" puts it plainly: a tensor is a `TensorImpl` holding a `Storage` plus
sizes, strides, a storage offset and a dtype. The data lives in the storage; the tensor is the
interpretation.

---

## 1. Tensors: the thing that remembers

### 1.1 The memory model: storage, shape, stride, offset

For `x = torch.arange(12).reshape(3, 4)` (int64):

- storage: 12 values, 96 bytes total
- shape: `(3, 4)`
- stride: `(4, 1)` → moving one row skips 4 elements, one column skips 1
- storage offset: `0`

A stride is measured in **elements**, not bytes, in PyTorch. NumPy's `ndarray.strides` is in
bytes: for the same float64 matrix NumPy reports `(24, 8)` while PyTorch reports `(3, 1)` ✓.
That single difference explains most "why don't my strides match" confusion.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="One flat storage of twelve int64 values and three tensors that share it, differing only in shape, stride and storage offset.">
<text class="h" x="20" y="24">One storage, three tensors</text>
<text class="s m" x="20" y="44">x = arange(12).reshape(3, 4) · int64 · 96 bytes of storage</text>
<text class="s" x="20" y="70">storage:</text>
<rect class="bx" x="86" y="54" width="32" height="26"/><text class="s mono" x="102" y="71" text-anchor="middle">0</text>
<rect class="bx" x="118" y="54" width="32" height="26"/><text class="s mono" x="134" y="71" text-anchor="middle">1</text>
<rect class="bx" x="150" y="54" width="32" height="26"/><text class="s mono" x="166" y="71" text-anchor="middle">2</text>
<rect class="bx" x="182" y="54" width="32" height="26"/><text class="s mono" x="198" y="71" text-anchor="middle">3</text>
<rect class="bx" x="214" y="54" width="32" height="26"/><text class="s mono" x="230" y="71" text-anchor="middle">4</text>
<rect class="bx" x="246" y="54" width="32" height="26"/><text class="s mono" x="262" y="71" text-anchor="middle">5</text>
<rect class="bx" x="278" y="54" width="32" height="26"/><text class="s mono" x="294" y="71" text-anchor="middle">6</text>
<rect class="bx" x="310" y="54" width="32" height="26"/><text class="s mono" x="326" y="71" text-anchor="middle">7</text>
<rect class="bx" x="342" y="54" width="32" height="26"/><text class="s mono" x="358" y="71" text-anchor="middle">8</text>
<rect class="bx" x="374" y="54" width="32" height="26"/><text class="s mono" x="390" y="71" text-anchor="middle">9</text>
<rect class="bx" x="406" y="54" width="32" height="26"/><text class="s mono" x="422" y="71" text-anchor="middle">10</text>
<rect class="bx" x="438" y="54" width="32" height="26"/><text class="s mono" x="454" y="71" text-anchor="middle">11</text>
<rect class="bx" x="20" y="100" width="440" height="46" rx="6"/>
<text class="s mono" x="32" y="119">x = arange(12).reshape(3, 4)</text>
<text class="s m" x="32" y="136">shape (3, 4) · stride (4, 1) · offset 0 · all 12 values</text>
<rect class="bx" x="20" y="156" width="440" height="46" rx="6"/>
<text class="s mono" x="32" y="175">y = x[1]</text>
<text class="s m" x="32" y="192">shape (4,) · stride (1,) · offset 4 → storage 4,5,6,7</text>
<rect class="bx" x="20" y="212" width="440" height="46" rx="6"/>
<text class="s mono" x="32" y="231">z = x[:, 1:3]</text>
<text class="s m" x="32" y="248">shape (3,2) · stride (4,1) · offset 1 → 1,2,5,6,9,10</text>
<text class="s m" x="20" y="292">Same values, different header: a view never allocates.</text>
</svg>
<figcaption>Every tensor is a header over one flat storage. Slicing only changes shape, stride and offset.</figcaption>
</figure>

Consequences that bite:

- `x[1]` and `x[:, 1:3]` share memory with `x`. Writing into them changes `x` ✓.
- The storage can be larger than the tensor: `y = torch.arange(10)[3:7]` has `storage_offset() == 3`
  and its storage still holds 10 elements ✓.
- `x.untyped_storage().nbytes()` is the whole block, `x.nbytes` is only what the header spans.
- Two tensors "equal" by value may share zero memory; two tensors that look unrelated may alias.
  `data_ptr()` compares the first element's address; `untyped_storage().data_ptr()` compares the block ✓.

### 1.2 Creation: who copies, who shares

| Call | What it does |
|---|---|
| `torch.tensor(data)` | Always copies; infers dtype (Python floats → default float32, ints → int64) ✓ |
| `torch.as_tensor(data)` | Shares if data is already a tensor / NumPy array with matching dtype and device, else copies ✓ |
| `torch.from_numpy(arr)` | Shares the ndarray's memory, both ways ✓ |
| `t.numpy()` | Shares back; CPU only, and refused when `requires_grad=True` ✓ |
| `torch.zeros / ones / empty / full` | Allocates new storage (`empty` is uninitialized) |
| `torch.arange / linspace / eye / rand / randn / randint` | Allocates new storage |
| `torch.*_like(t)` | Same shape, dtype and device as `t` |
| `t.clone()` | New storage, same values |
| `t.detach()` | New header, same storage, no autograd history |

Verified: mutating the NumPy array after `torch.tensor(a)` leaves the tensor alone, while
`as_tensor(a)` and `from_numpy(a)` see the change ✓. This is why DataLoader workers and dataset
code must be careful: a tensor made with `as_tensor` aliases the array it came from.

Defaults worth knowing: `torch.get_default_dtype()` is `float32` (NumPy's default is `float64`,
and `torch.tensor(np.array([1.0]))` keeps `float64` ✓); integer literals become `int64`; a Python
float becomes `float32` unless the default dtype was changed with `torch.set_default_dtype` ✓.
`torch.set_default_device("cuda")` and the `with torch.device("cuda"):` context manager decide
where new tensors are born ✓.

`torch.tensor(3.0)` is 0-dimensional: `shape` is `torch.Size([])`, `numel()` is 1 ✓. `.item()`
returns a Python number but only for single-element tensors; on a 2-element tensor it raises
`a Tensor with 2 elements cannot be converted to Scalar` ✓. On a CUDA tensor `.item()`
synchronizes the device.

### 1.3 Data types

| dtype | bytes | Typical use |
|---|---:|---|
| `float64` (`double`) | 8 | NumPy interop, scientific accumulation |
| `float32` (`float`) | 4 | The default for parameters and training |
| `float16` (`half`) | 2 | Fast mixed precision, small range |
| `bfloat16` | 2 | Mixed precision with fp32's range |
| `float8_*` (e4m3, e5m2) | 1 | Inference / some modern training |
| `int64` (`long`) | 8 | Indices, embedding input, default integer |
| `int32`, `int16`, `int8` | 4, 2, 1 | Quantization, compact storage |
| `uint8` | 1 | Images, byte data |
| `bool` | 1 | Masks |
| `complex64`, `complex128` | 8, 16 | FFT, complex math |

Element sizes ✓. `t.element_size()` × `t.numel()` = `t.nbytes`.

**Promotion.** When dtypes meet, PyTorch picks the result by category: complex > floating >
integral > boolean, then the wider type inside a category. Python scalars are treated as "weak":
they adapt to the tensor instead of promoting it.

- `int64 + float32 → float32` ✓
- `uint8 + int8 → int16` ✓ (no unsigned/signed ambiguity)
- `int64 + 1.5 → float32` ✓ (the Python float is weak, it does not force float64)
- `bool + bool → bool` ✓ (it behaves as logical OR); `bool * 2 → int64` ✓

**One big exception:** matrix multiplication does not promote. `float32 @ float64` raises
`dot : expected both vectors to have same dtype, but found Float and Double` ✓. Cast explicitly.

**Precision.** The fp16/bf16 distinction is about where you spend the 16 bits:

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Bit layouts of float32, float16 and bfloat16 at the same scale, showing that bfloat16 keeps float32's exponent range while float16 keeps more mantissa precision.">
<text class="h" x="20" y="24">Same 16 bits, different trade</text>
<text class="s m" x="20" y="44">one square = one bit · sign · exponent · mantissa</text>
<text class="s" x="20" y="72">float32</text>
<rect class="fm" x="100" y="58" width="9" height="26"/><rect class="fa" x="109" y="58" width="72" height="26"/><rect class="bx" x="181" y="58" width="207" height="26"/>
<text class="s m" x="100" y="100">1 · 8 · 23 · range 1.2e-38 … 3.4e38 · eps 1.2e-7</text>
<text class="s" x="20" y="140">float16</text>
<rect class="fm" x="100" y="126" width="9" height="26"/><rect class="fa" x="109" y="126" width="45" height="26"/><rect class="bx" x="154" y="126" width="90" height="26"/>
<text class="s m" x="100" y="168">1 · 5 · 10 · range 6e-8 … 65504 · eps 9.8e-4</text>
<text class="s" x="20" y="208">bfloat16</text>
<rect class="fm" x="100" y="194" width="9" height="26"/><rect class="fa" x="109" y="194" width="72" height="26"/><rect class="bx" x="181" y="194" width="63" height="26"/>
<text class="s m" x="100" y="236">1 · 8 · 7 · range 1.2e-38 … 3.39e38 · eps 7.8e-3</text>
<text class="s m" x="20" y="276">fp16: 65504 + 100 → inf, and 1e-8 → 0 (underflow).</text>
<text class="s m" x="20" y="296">bf16: 1e-8 survives, but only ~3 decimal digits of precision.</text>
</svg>
<figcaption>bfloat16 keeps float32's exponent and drops mantissa bits. float16 buys precision and gives up range.</figcaption>
</figure>

Verified: fp16 max is 65504 and `65504 + 100 → inf`; `1e-8` becomes 0 in fp16 but survives as
`1.001e-08` in bf16; bf16 max is `3.3895e38`, fp16 eps `9.77e-4`, bf16 eps `7.8e-3` ✓.
That is why fp16 training needs a `GradScaler` (scale up small gradients before they underflow)
while bf16 usually does not, and why bf16 is the default mixed-precision choice on Ampere and
newer GPUs. `torch.autocast` keeps the master weights in fp32 and runs chosen ops in the lower
precision; it is a per-op policy, not a global cast.

---

## 2. Reshaping and views

### 2.1 view, reshape, contiguous

- `view(shape)` **never copies**. It succeeds only when the requested shape is compatible with
  the existing strides (each new dimension is a subspace of an old one, or spans dimensions that
  are contiguous in the required order).
- `reshape(shape)` returns a view when possible, otherwise copies (equivalent to
  `contiguous().view(...)`). The docs recommend `reshape` when you are not sure.
- `contiguous()` returns `self` if already contiguous, otherwise allocates a C-order copy ✓.

The classic failure:

```python
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
y = x.t()                 # strides (1, 4): not contiguous
y.view(-1)               # RuntimeError
```

The message is exact and worth recognizing:

> view size is not compatible with input tensor's size and stride (at least one dimension spans
> across two contiguous subspaces). Use .reshape(...) instead.

`y.reshape(-1)` succeeds and returns a **copy** (a different storage pointer) ✓. The values come
out in transposed order: `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]` ✓.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Flowchart: a contiguous tensor can be viewed without copying, while a transposed tensor fails view and must be reshaped, which copies.">
<defs><marker id="p188b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">view never copies · reshape may</text>
<text class="s ok" x="20" y="52">contiguous</text>
<text class="s wa" x="260" y="52">after .t() or .permute()</text>
<rect class="bxo" x="20" y="62" width="210" height="34" rx="6"/><text class="s mono" x="125" y="84" text-anchor="middle">x: strides (4, 1)</text>
<rect class="bx" x="260" y="62" width="200" height="34" rx="6"/><text class="s mono" x="360" y="84" text-anchor="middle">y = x.t(): (1, 4)</text>
<path class="lo" d="M125,96 V116" marker-end="url(#p188b)"/>
<path class="la" d="M360,96 V116" marker-end="url(#p188b)"/>
<rect class="bxo" x="20" y="116" width="210" height="34" rx="6"/><text class="s mono" x="125" y="138" text-anchor="middle">x.view(12)</text>
<rect class="bx" x="260" y="116" width="200" height="34" rx="6"/><text class="s mono" x="360" y="138" text-anchor="middle">y.view(12)</text>
<path class="lo" d="M125,150 V170" marker-end="url(#p188b)"/>
<path class="lw" d="M360,150 V170" marker-end="url(#p188b)"/>
<rect class="bxo" x="20" y="170" width="210" height="48" rx="6"/><text class="s" x="125" y="190" text-anchor="middle">same storage</text><text class="s m" x="125" y="207" text-anchor="middle">no bytes copied</text>
<rect class="bxw" x="260" y="170" width="200" height="48" rx="6"/><text class="s" x="360" y="190" text-anchor="middle">RuntimeError: view size</text><text class="s" x="360" y="207" text-anchor="middle">not compatible …</text>
<path class="la" d="M360,218 V238" marker-end="url(#p188b)"/>
<rect class="bx" x="260" y="238" width="200" height="48" rx="6"/><text class="s" x="360" y="258" text-anchor="middle">y.reshape(12)</text><text class="s m" x="360" y="275" text-anchor="middle">copies into new storage</text>
<text class="s m" x="20" y="316">expand(): stride 0 is not viewable; reshape copies.</text>
</svg>
<figcaption>view is a pure header rewrite. reshape falls back to contiguous() plus view when the strides do not fit.</figcaption>
</figure>

### 2.2 Permutation and contiguity

- `t()` / `transpose(d0, d1)` swap two dims by swapping their strides. No copy.
- `permute(*dims)` reorders all dims the same way. No copy.
- `x.T` reverses all dims. For more than 2 dims it emits a warning and is rarely what you want ✓.
- `is_contiguous()` asks whether the strides match row-major order. A permuted tensor is usually
  not contiguous ✓. `is_contiguous(memory_format=torch.channels_last)` asks a different question.
- Channels-last is just strides: a `(10, 3, 32, 32)` NCHW tensor in channels-last has strides
  `(3072, 1, 96, 3)` ✓, so it is non-contiguous by the default test but contiguous as channels-last.
- `flatten`, `squeeze`, `unsqueeze` return views when they can; `flatten` on a non-contiguous
  tensor may copy.
- `flip` copies ✓, because PyTorch does not support negative strides: `x[::-1]` raises
  `ValueError: step must be greater than zero` ✓.
- `x.contiguous()` on an already-contiguous tensor is free and returns `x` itself ✓.

### 2.3 expand, repeat and overlapping memory

`expand` fakes a larger tensor by setting the stride of a size-1 dimension to **0**:
`torch.zeros(1, 3).expand(4, 3)` has shape `(4, 3)` and stride `(0, 1)`, and shares storage ✓.

- `repeat` really copies.
- An expanded tensor has many indices pointing at one element, so in-place writes are refused:
  `unsupported operation: more than one element of the written-to tensor refers to a single
  memory location. Please clone() the tensor before performing the operation.` ✓
- `expand(...).view(...)` fails like a transpose; `.reshape(...)` copies ✓.

`as_strided(size, stride, storage_offset)` is the raw constructor behind all of this. The docs
warn that overlapping views make in-place behavior undefined. Sliding windows and patches are
often built with it.

### 2.4 Aliasing across the API boundary

- `t.numpy()` shares memory (verified: writing the ndarray changes the tensor) ✓. It requires a
  CPU tensor and no grad: `Can't call numpy() on Tensor that requires grad. Use
  tensor.detach().numpy() instead.` ✓. `t.numpy(force=True)` handles both restrictions.
- `torch.from_numpy` shares in the other direction.
- `torch.save` preserves view relationships: saving `[numbers, numbers[1::2]]` writes **one**
  storage and reloads both tensors still sharing it. The flip side: saving `large[0:5]` writes
  the whole 999-element storage unless you `.clone()` first (documented).
- `detach()` shares storage; `clone()` does not.

---

## 3. Broadcasting semantics

Broadcasting answers "how can shapes that differ still meet?". The rules, from the PyTorch and
NumPy docs:

1. Align shapes from the **right**.
2. Missing leading dimensions count as 1.
3. A dimension of size 1 stretches to the other size.
4. If two sizes differ and neither is 1 → error.

`(3, 1) + (1, 4) → (3, 4)` ✓. `(5, 3, 1) * (2, 1, 4) → (5, 2, 4)`.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A column of three values plus a row of four values broadcasts into a three by four grid of sums.">
<defs><marker id="p188c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Broadcasting: (3, 1) + (1, 4)</text>
<text class="s" x="40" y="54">a (3, 1)</text>
<text class="s" x="140" y="54">b (1, 4)</text>
<rect class="bxa" x="40" y="60" width="60" height="28"/><text class="s mono" x="70" y="79" text-anchor="middle">1</text>
<rect class="bxa" x="40" y="88" width="60" height="28"/><text class="s mono" x="70" y="107" text-anchor="middle">2</text>
<rect class="bxa" x="40" y="116" width="60" height="28"/><text class="s mono" x="70" y="135" text-anchor="middle">3</text>
<text class="l" x="114" y="108">+</text>
<rect class="bx" x="140" y="60" width="60" height="28"/><text class="s mono" x="170" y="79" text-anchor="middle">10</text>
<rect class="bx" x="200" y="60" width="60" height="28"/><text class="s mono" x="230" y="79" text-anchor="middle">20</text>
<rect class="bx" x="260" y="60" width="60" height="28"/><text class="s mono" x="290" y="79" text-anchor="middle">30</text>
<rect class="bx" x="320" y="60" width="60" height="28"/><text class="s mono" x="350" y="79" text-anchor="middle">40</text>
<path class="la" d="M70,150 V172" marker-end="url(#p188c)"/>
<path class="la" d="M290,96 V172" marker-end="url(#p188c)"/>
<text class="s" x="40" y="196">a + b (3, 4)</text>
<rect class="bx" x="40" y="204" width="60" height="28"/><text class="s mono" x="70" y="223" text-anchor="middle">11</text>
<rect class="bx" x="100" y="204" width="60" height="28"/><text class="s mono" x="130" y="223" text-anchor="middle">21</text>
<rect class="bx" x="160" y="204" width="60" height="28"/><text class="s mono" x="190" y="223" text-anchor="middle">31</text>
<rect class="bx" x="220" y="204" width="60" height="28"/><text class="s mono" x="250" y="223" text-anchor="middle">41</text>
<rect class="bx" x="40" y="232" width="60" height="28"/><text class="s mono" x="70" y="251" text-anchor="middle">12</text>
<rect class="bx" x="100" y="232" width="60" height="28"/><text class="s mono" x="130" y="251" text-anchor="middle">22</text>
<rect class="bx" x="160" y="232" width="60" height="28"/><text class="s mono" x="190" y="251" text-anchor="middle">32</text>
<rect class="bx" x="220" y="232" width="60" height="28"/><text class="s mono" x="250" y="251" text-anchor="middle">42</text>
<rect class="bx" x="40" y="260" width="60" height="28"/><text class="s mono" x="70" y="279" text-anchor="middle">13</text>
<rect class="bx" x="100" y="260" width="60" height="28"/><text class="s mono" x="130" y="279" text-anchor="middle">23</text>
<rect class="bx" x="160" y="260" width="60" height="28"/><text class="s mono" x="190" y="279" text-anchor="middle">33</text>
<rect class="bx" x="220" y="260" width="60" height="28"/><text class="s mono" x="250" y="279" text-anchor="middle">43</text>
<text class="s m" x="320" y="220">each cell =</text>
<text class="s m" x="320" y="238">one a value</text>
<text class="s m" x="320" y="256">+ one b value</text>
<text class="s m" x="20" y="316">Right-align · 1 stretches · other sizes must match.</text>
<text class="s m" x="20" y="336">expand allocates nothing; the op still reads both operands.</text>
</svg>
<figcaption>Broadcasting is index arithmetic, not copying: the size-1 dimension is reused with stride 0.</figcaption>
</figure>

Practical notes:

- `expand` is broadcasting made explicit. `torch.broadcast_shapes` computes the result shape.
- In-place ops must not grow their output: `c` of shape `(1, 3)` cannot `add_` a `(3, 1)` operand
  and produce `(3, 3)` in place; it errors ✓.
- The classic silent bug: `a` of shape `(B, 1)` plus `b` of shape `(B,)` gives `(B, B)`, not
  elementwise per-row. If you wanted `(B,)`, use `a.squeeze(1)` or `b.unsqueeze(1)`.
- Broadcast can explode memory in a materialized op: `(N, 1, 1) * (1, M, K)` allocates `(N, M, K)`.
- The 0-dim CPU scalar is a special case across devices too (section 4).
- Matrix multiplication broadcasts batch dimensions, e.g. `(B, N, K) @ (K, M) → (B, N, M)`.

---

## 4. Device management: the same-room rule

### 4.1 What a device is

`torch.device` has a type and an optional index: `cpu`, `cuda`, `cuda:0`, `mps` (Apple),
`xpu` (Intel), `meta` (no data). `torch.device("cuda")` has `index=None` and is **not equal** to
`torch.device("cuda:0")` ✓: it means "the current CUDA device", resolved when a tensor is created.
A tensor's device is fixed at creation: `t.device`, `t.is_cuda`. The selected device changes with
`torch.cuda.set_device`, `with torch.cuda.device(1):`, or `with torch.device("cuda:1"):`.

Every operation requires all tensor operands, and the model's parameters, in the same room:

> Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!

✓ (exact message). Two GPUs are two rooms too; cross-GPU ops are refused except `copy_` and
explicit transfer methods (documented).

### 4.2 The .to() asymmetry

<figure class="dg">
<svg viewBox="0 0 480 345" role="img" aria-label="CPU and GPU boxes with model and inputs moved across, then two rules: tensor.to returns a new tensor, module.to is in place.">
<defs><marker id="p188e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The same-room rule</text>
<rect class="bx" x="20" y="40" width="200" height="120" rx="6"/>
<text class="h" x="32" y="62">CPU</text>
<rect class="bxa" x="32" y="72" width="176" height="30" rx="4"/><text class="s" x="120" y="92" text-anchor="middle">model (parameters)</text>
<rect class="bxa" x="32" y="112" width="176" height="30" rx="4"/><text class="s" x="120" y="132" text-anchor="middle">inputs</text>
<rect class="bx" x="260" y="40" width="200" height="120" rx="6"/>
<text class="h" x="272" y="62">GPU (cuda:0)</text>
<rect class="bxo" x="272" y="72" width="176" height="30" rx="4"/><text class="s" x="360" y="92" text-anchor="middle">model.to("cuda")</text>
<rect class="bxo" x="272" y="112" width="176" height="30" rx="4"/><text class="s" x="360" y="132" text-anchor="middle">inputs.to("cuda")</text>
<path class="la" d="M208,87 H260" marker-end="url(#p188e)"/>
<path class="la" d="M208,127 H260" marker-end="url(#p188e)"/>
<rect class="bxw" x="20" y="184" width="440" height="48" rx="6"/>
<text class="s" x="32" y="203">tensor.to(device) → a NEW tensor; the original stays put.</text>
<text class="s mono m" x="32" y="221">inputs = inputs.to(device)   # reassign</text>
<rect class="bxo" x="20" y="244" width="440" height="48" rx="6"/>
<text class="s" x="32" y="263">module.to(device) → modifies in place and returns self.</text>
<text class="s mono m" x="32" y="281">model.to(device)            # no reassignment needed</text>
<text class="s wa" x="20" y="320">CPU + GPU: RuntimeError: two devices found (cuda:0, cpu).</text>
<text class="s m" x="20" y="338">Exception: a 0-dim CPU scalar may join a GPU op.</text>
</svg>
<figcaption>.to() on a tensor is functional; .to() on a module is in-place. Forgetting the reassignment is the most common device bug.</figcaption>
</figure>

Verified:

- `x.to("cpu") is x` when x is already CPU → `True`; `x.to(torch.float64) is x` → `False` ✓.
- `nn.Linear(...).to("cpu")` returns the very same module object ✓.
- A model moved to CUDA but an optimizer created before the move keeps its state tensors on CPU;
  the next `optimizer.step()` raises the same device-mismatch error ✓. Build the optimizer after
  moving the model, or move the state too.

### 4.3 The one exception

A **0-dimensional CPU scalar** may take part in a GPU operation; PyTorch transfers it implicitly:
`torch.ones(()) + torch.ones(1).cuda()` works ✓. The reverse does not:
`torch.ones(1) + torch.ones(()).cuda()` raises the device error ✓. This is why a CPU scalar can
join a GPU op, but a GPU scalar cannot join a CPU op.

Also: `loss.item()` on GPU returns a Python number (device sync), and `float(gpu_tensor)` /
`bool(gpu_tensor)` sync too. Keep them out of hot loops.

### 4.4 The CPU → GPU workflow

1. Pick the device once: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
   (`"mps"` on Apple Silicon, where operator coverage is still incomplete).
2. Build the model, then `model.to(device)` once.
3. Build the optimizer **after** the move.
4. Per batch: `inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, ...)`.
5. `optimizer.zero_grad()`, forward, loss, `loss.backward()`, `optimizer.step()`.
6. For logging, `loss.detach().item()` or `loss.detach().cpu()`: keeping the tensor keeps the graph
   and its GPU memory alive.
7. For checkpoints, save `state_dict()` (CPU-friendly) and load with `map_location=device`.
8. For timing, call `torch.cuda.synchronize()` first: kernels are enqueued asynchronously.

`pin_memory=True` in a DataLoader returns page-locked CPU batches ✓ (verified), and
`non_blocking=True` only overlaps the host-to-device copy when the source is pinned and the copy
runs on a separate stream (documented). Pageable memory must first be staged through a pinned
buffer, so the transfer is effectively synchronous. Pinning costs RAM and is blocking on the
main thread; the DataLoader hides that in a worker thread.

### 4.5 Asynchronous execution and the caching allocator

CUDA calls are asynchronous: a kernel is queued, Python returns, and the error (if any) surfaces
later, often at the next sync point (`.item()`, `.cpu()`, `torch.cuda.synchronize()`). That is why
a traceback can point at the wrong line.

The caching allocator keeps freed GPU blocks for reuse. So:

- `torch.cuda.memory_allocated()` = bytes held by live tensors.
- `torch.cuda.memory_reserved()` = bytes the allocator holds from CUDA (what `nvidia-smi` shows).
- `torch.cuda.empty_cache()` releases cached blocks, not live tensors.
- An OOM can happen with free memory visible, or not happen with little free memory: fragmentation
  and reservation matter, not just the sum.

`CUDA_VISIBLE_DEVICES=1` hides the other GPUs and **renumbers** the visible one to `cuda:0`; it is
read when the CUDA context initializes, so setting it after the first CUDA call has no effect
(documented by NVIDIA and confirmed on the PyTorch forum).

### 4.6 Meta and other devices

The `meta` device holds shape/dtype metadata and no data: `torch.empty(2, 3, device="meta")`
has a storage of 24 bytes of metadata for float32 and `.to("cpu")` raises
`Cannot copy out of meta tensor; no data!` ✓. It is used to instantiate huge models without
allocating weights, then fill them with `to_empty` and a `state_dict`. `torch.load(..., map_location="meta")`
does the same for checkpoints.

---

## 5. Gotchas that will eat your afternoon

| Symptom | Cause | Fix |
|---|---|---|
| Device-mismatch RuntimeError on line N | `x.to(device)` result not reassigned | `x = x.to(device)`; modules are in-place, tensors are not |
| `view` RuntimeError after `t()`/`permute`/`expand` | non-contiguous strides or stride 0 | `.reshape(...)` or `.contiguous().view(...)` |
| In-place error "more than one element … single memory location" | writing into an expanded view | `.clone()` first, or write into a real tensor |
| Huge checkpoint for a tiny slice | `torch.save` saves the whole storage | `small.clone()` before saving |
| Silently wrong shape `(B, B)` | `(B, 1)` + `(B,)` broadcast | `squeeze`/`unsqueeze` to align |
| Loss climbs / NaNs in fp16 | overflow or underflow | bf16, or `GradScaler` with fp16 |
| `matmul` dtype error | no promotion for matmul | cast both operands to one dtype |
| Model trains but optimizer errors after `.cuda()` | optimizer state left on CPU | create optimizer after moving the model |
| `numpy()` fails | requires grad, or tensor on GPU | `.detach().cpu().numpy()` |
| GPU memory grows every step | logging loss tensors (graph kept) | `loss.item()` / `loss.detach()` |
| `nvidia-smi` shows more than `memory_allocated()` | caching allocator reservation | compare reserved vs allocated; `empty_cache()` |
| `x[::-1]` ValueError | no negative strides | `torch.flip(x, [0])` (copies) |

---

## 6. Sources

Primary:

- PyTorch docs, *torch.Tensor*: https://docs.pytorch.org/docs/stable/tensors.html
- PyTorch docs, *Tensor Attributes* (dtype, device, layout): https://docs.pytorch.org/docs/stable/tensor_attributes.html
- PyTorch docs, *Tensor Views*: https://docs.pytorch.org/docs/stable/tensor_view.html
- PyTorch docs, *Broadcasting semantics*: https://docs.pytorch.org/docs/stable/notes/broadcasting.html
- PyTorch docs, *CUDA semantics*: https://docs.pytorch.org/docs/stable/notes/cuda.html
- PyTorch docs, *Serialization semantics*: https://docs.pytorch.org/docs/stable/notes/serialization.html
- PyTorch docs, *Meta device*: https://docs.pytorch.org/docs/stable/meta.html
- PyTorch docs, *Automatic Mixed Precision*: https://docs.pytorch.org/docs/stable/amp.html
- PyTorch docs, `Tensor.view`, `Tensor.reshape`, `Tensor.to`, `Tensor.expand`, `torch.as_strided`,
  `torch.Tensor.contiguous`, `torch.device`
- PyTorch tutorial, *Channels Last Memory Format*: https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html
- PyTorch tutorial, *non_blocking and pin_memory*: https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html
- NumPy docs, *Broadcasting*: https://numpy.org/doc/stable/user/basics.broadcasting.html
- NVIDIA, *CUDA Programming Guide: environment variables*: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html

Explainers and cross-checks:

- ezyang, *PyTorch internals*: https://blog.ezyang.com/2019/05/pytorch-internals/
- Kalamkar et al., *A Study of BFLOAT16 for Deep Learning Training*: https://arxiv.org/abs/1905.12322
- PyTorch forum, *nvidia-smi vs memory_allocated*: https://discuss.pytorch.org/t/discrepancy-between-nvidia-smi-and-torch-cuda-memory-allocated/182194
- PyTorch forum, *Running on a specific GPU device*: https://discuss.pytorch.org/t/running-on-specific-gpu-device/89841
- PyTorch forum, *Can't call numpy() on Tensor that requires grad*: https://discuss.pytorch.org/t/runtimeerror-cant-call-numpy-on-tensor-that-requires-grad-use-tensor-detach-numpy-instead/158743
