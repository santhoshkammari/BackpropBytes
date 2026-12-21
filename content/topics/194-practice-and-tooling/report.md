# 194 — Practice & tooling

**Part:** Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

This is the drill page for the PyTorch section. It adds no new concept: it is the set of advanced tensor operations you should be able to write from memory, plus the tools that prove your answer. Read the two long reads beside it first: `ch08/03-pytorch-training.md` (the training loop) and `ch08/04-frameworks-tensorflow-keras-jax.md` (the framework contract).

Every number below was produced by running the code on PyTorch 2.13.0+cu130 on CPU, so each drill has a checked expected output, not a remembered one. The habit is always the same: before running, say the shape, dtype, device and contiguity; then run; then compare with `torch.testing.assert_close`, never with `==`.

## Drill 1: shapes and broadcasting

**Prompt:** given `x` of shape `(2,3,4)` and `y` of shape `(2,5,4)`, compute all pairwise distances without a loop.

The rule: align shapes from the right. Two sizes are compatible if they are equal, one of them is `1`, or one of them is missing. Here the middle dims `3` and `5` conflict, so insert new axes for the pairwise part: `x[:, :, None, :]` is `(2,3,1,4)` and `y[:, None, :, :]` is `(2,1,5,4)`; they broadcast to `(2,3,5,4)`, and reducing the last dim gives `(2,3,5)`. `torch.cdist` does exactly this and matches the manual version.

```python
x, y = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
torch.cdist(x, y).shape                     # (2, 3, 5)
(x[:, :, None, :] - y[:, None, :, :]).shape  # (2, 3, 5, 4)
t = torch.arange(3).reshape(3, 1)
t.expand(3, 4).stride()                     # (1, 0): no copy
t.repeat(1, 4).stride()                     # (4, 1): real copy
```

`expand` only pretends the data is bigger: the stretched dimension gets stride 0, every index reads the same element, and the storage pointer does not change. `repeat` allocates. That is why an in-place op on an expanded tensor is refused (`t.expand(3, 4).add_(1)` raises `unsupported operation: more than one element of the written-to tensor refers to a single memory location`), while a single-element assignment such as `e[0, 0] = 99` is allowed and writes through to the base tensor.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Broadcasting aligns shapes from the right. (2, 3, 4) and (2, 5, 4) conflict because 3 is not 5. Inserting a new axis gives (2, 3, 1, 4) and (2, 1, 5, 4), which stretch to (2, 3, 5, 4).">
<text class="h" x="20" y="22">Line up from the right</text>
<text class="s m" x="20" y="53">A</text>
<rect class="bx" x="60" y="34" width="54" height="28" rx="4"/><text class="mono" x="87" y="53" text-anchor="middle">2</text>
<rect class="bx" x="120" y="34" width="54" height="28" rx="4"/><text class="mono" x="147" y="53" text-anchor="middle">3</text>
<rect class="bx" x="180" y="34" width="54" height="28" rx="4"/><text class="mono" x="207" y="53" text-anchor="middle">4</text>
<text class="s m" x="20" y="87">B</text>
<rect class="bx" x="60" y="68" width="54" height="28" rx="4"/><text class="mono" x="87" y="87" text-anchor="middle">2</text>
<rect class="bxw" x="120" y="68" width="54" height="28" rx="4"/><text class="mono" x="147" y="87" text-anchor="middle">5</text>
<rect class="bx" x="180" y="68" width="54" height="28" rx="4"/><text class="mono" x="207" y="87" text-anchor="middle">4</text>
<text class="s wa" x="252" y="87">3 vs 5: no match</text>
<path class="gr" d="M20,112 H460"/>
<text class="h" x="20" y="138">Insert an axis to go pairwise</text>
<text class="s mono m" x="20" y="168">x[:, :, None, :]</text>
<rect class="bx" x="160" y="150" width="46" height="28" rx="4"/><text class="mono" x="183" y="169" text-anchor="middle">2</text>
<rect class="bx" x="212" y="150" width="46" height="28" rx="4"/><text class="mono" x="235" y="169" text-anchor="middle">3</text>
<rect class="bxo" x="264" y="150" width="46" height="28" rx="4"/><text class="mono" x="287" y="169" text-anchor="middle">1</text>
<rect class="bx" x="316" y="150" width="46" height="28" rx="4"/><text class="mono" x="339" y="169" text-anchor="middle">4</text>
<text class="s mono m" x="20" y="202">y[:, None, :, :]</text>
<rect class="bx" x="160" y="184" width="46" height="28" rx="4"/><text class="mono" x="183" y="203" text-anchor="middle">2</text>
<rect class="bxo" x="212" y="184" width="46" height="28" rx="4"/><text class="mono" x="235" y="203" text-anchor="middle">1</text>
<rect class="bx" x="264" y="184" width="46" height="28" rx="4"/><text class="mono" x="287" y="203" text-anchor="middle">5</text>
<rect class="bx" x="316" y="184" width="46" height="28" rx="4"/><text class="mono" x="339" y="203" text-anchor="middle">4</text>
<text class="s ok" x="20" y="244">result</text>
<rect class="bxa" x="160" y="226" width="46" height="28" rx="4"/><text class="mono" x="183" y="245" text-anchor="middle">2</text>
<rect class="bxa" x="212" y="226" width="46" height="28" rx="4"/><text class="mono" x="235" y="245" text-anchor="middle">3</text>
<rect class="bxa" x="264" y="226" width="46" height="28" rx="4"/><text class="mono" x="287" y="245" text-anchor="middle">5</text>
<rect class="bxa" x="316" y="226" width="46" height="28" rx="4"/><text class="mono" x="339" y="245" text-anchor="middle">4</text>
<text class="s m" x="20" y="278">a 1 (or a missing dim) stretches to the other size;</text>
<text class="s m" x="20" y="296">expand does it with stride 0, repeat copies.</text>
</svg>
<figcaption>Same dims line up from the right; a 1 stretches. expand stretches for free, repeat makes a real copy.</figcaption>
</figure>

## Drill 2: indexing, gather and scatter

**Prompt:** write `out[i][j] = X[i][idx[i][j]]` for `dim=1`, then invert it.

`gather(dim, index)` walks each position of `index` and copies the element at that position along `dim`; all other coordinates come from the position itself. It does not broadcast: the index shape *is* the output shape. `take_along_dim` is the broadcasting version. `scatter_(dim, index, src)` runs the same arrows backwards: `X[i][index[i][j]] = src[i][j]`. With duplicate indices `scatter_` keeps one of the writes (the docs call it nondeterministic on CUDA), so use `scatter_add_` when you mean to accumulate, and `index_add_` for the embedding-table pattern.

```python
X = torch.tensor([[10, 11, 12], [20, 21, 22]])
idx = torch.tensor([[2, 0], [1, 1]])
X.gather(1, idx)                 # [[12, 10], [21, 21]]
rows = torch.arange(2)[:, None]
X[rows, idx]                    # same thing: [[12, 10], [21, 21]]
torch.take_along_dim(X, idx, 1)  # same; broadcasts where gather cannot
```

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="gather with dim 1 reads X of shape 2 by 3 at the indices in idx, giving out of shape 2 by 2. For row 0, idx is 2 and 0, so out is 12 and 10. scatter_ runs the arrows backwards: X at idx gets src. With duplicate indices scatter_ keeps one write while scatter_add_ sums them.">
<defs><marker id="d194a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d194b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d194c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">gather and scatter_ are inverses</text>
<rect class="bxa" x="30" y="44" width="140" height="46" rx="5"/><text class="mono" x="100" y="72" text-anchor="middle">X (2, 3)</text>
<rect class="bxa" x="310" y="44" width="140" height="46" rx="5"/><text class="mono" x="380" y="72" text-anchor="middle">out (2, 2)</text>
<path class="la" d="M172,58 H308" marker-end="url(#d194a)"/>
<text class="s" x="240" y="52" text-anchor="middle">gather(1, idx)</text>
<path class="lo" d="M308,84 H172" marker-end="url(#d194b)"/>
<text class="s" x="240" y="102" text-anchor="middle">scatter_(1, idx, src)</text>
<rect class="bx" x="175" y="118" width="130" height="40" rx="5"/><text class="mono" x="240" y="143" text-anchor="middle">idx (2, 2)</text>
<path class="ln dash" d="M240,118 V92" marker-end="url(#d194c)"/>
<text class="s m" x="50" y="182">X[0]</text>
<rect class="bx" x="50" y="190" width="44" height="30"/><text class="mono" x="72" y="210" text-anchor="middle">10</text>
<rect class="bx" x="100" y="190" width="44" height="30"/><text class="mono" x="122" y="210" text-anchor="middle">11</text>
<rect class="bxa" x="150" y="190" width="44" height="30"/><text class="mono" x="172" y="210" text-anchor="middle">12</text>
<text class="s m" x="50" y="238">idx[0]</text>
<rect class="bxa" x="50" y="246" width="44" height="28"/><text class="mono" x="72" y="265" text-anchor="middle">2</text>
<rect class="bxo" x="100" y="246" width="44" height="28"/><text class="mono" x="122" y="265" text-anchor="middle">0</text>
<path class="la" d="M72,244 L168,224" marker-end="url(#d194a)"/>
<path class="lo" d="M122,244 L76,224" marker-end="url(#d194b)"/>
<text class="s m" x="250" y="238">out[0]</text>
<rect class="bxa" x="250" y="246" width="44" height="28"/><text class="mono" x="272" y="265" text-anchor="middle">12</text>
<rect class="bxo" x="300" y="246" width="44" height="28"/><text class="mono" x="322" y="265" text-anchor="middle">10</text>
<text class="s mono m" x="360" y="265">out = [12, 10]</text>
<text class="s" x="20" y="304">duplicate index: scatter_ keeps one write,</text>
<text class="s" x="20" y="324">scatter_add_ sums them; idx shape = out shape.</text>
</svg>
<figcaption>gather follows each index into the source row; scatter_ writes the same arrows backwards. Neither broadcasts, and duplicates need scatter_add_.</figcaption>
</figure>

A few more indexing facts worth drilling: boolean-mask indexing flattens the selection to 1-D (`z[z > 0]` has one row per selected value) while `torch.where` keeps the shape; `masked_select` is the same flattening; `topk` returns sorted values and indices by default, and `scores.gather(-1, topk.indices)` gives back `topk.values`; assigning through a mask (`m[m % 2 == 0] = -1`) writes back in place; and basic indexing (`X[0]`) is a view while advanced indexing (`X[rows, idx]`) is a copy.

## Drill 3: einsum, matmul, bmm, tensordot

**Prompt:** write scaled dot-product attention in one line, then split its heads without a copy if you can.

`einsum` names each axis with a letter: a letter that appears in two inputs is contracted, a letter in the output is kept, a letter missing from the output is summed over. That makes `"bhtd,bhsd->bhts"` the scores and `"bhts,bhsd->bhtd"` the values, and both are exactly the matmuls you would write by hand. `matmul` broadcasts batch dimensions; `bmm` requires two 3-D tensors and does not broadcast; `tensordot` is einsum with an integer number of contracted dims.

```python
q = torch.randn(2, 3, 4, 6)      # B H T D
k = torch.randn(2, 3, 5, 6)      # B H S D
s = torch.einsum("bhtd,bhsd->bhts", q, k)          # (2, 3, 4, 5)
torch.allclose(s, q @ k.transpose(-2, -1))         # True
a = torch.softmax(s, -1)
torch.allclose(torch.einsum("bhts,bhsd->bhtd", a, k), a @ k)  # True
```

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Attention data flow. q of shape (B, H, T, D) and k of shape (B, H, S, D) combine by einsum bhtd, bhsd to bhts into scores of shape (B, H, T, S). Softmax gives attention weights. Those weights combine with v of shape (B, H, S, D) by bhts, bhsd to bhtd into the output of shape (B, H, T, D).">
<defs><marker id="d194d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Attention is two einsums</text>
<rect class="bxa" x="20" y="44" width="150" height="48" rx="5"/><text class="mono" x="95" y="66" text-anchor="middle">q (B,H,T,D)</text><text class="s mono m" x="95" y="82" text-anchor="middle">bhtd</text>
<rect class="bxa" x="310" y="44" width="150" height="48" rx="5"/><text class="mono" x="385" y="66" text-anchor="middle">k (B,H,S,D)</text><text class="s mono m" x="385" y="82" text-anchor="middle">bhsd</text>
<rect class="bx" x="165" y="128" width="150" height="48" rx="5"/><text class="mono" x="240" y="150" text-anchor="middle">scores (B,H,T,S)</text><text class="s mono m" x="240" y="166" text-anchor="middle">bhts</text>
<path class="la" d="M95,92 C95,112 240,106 240,126" marker-end="url(#d194d)"/>
<path class="la" d="M385,92 C385,112 240,106 240,126" marker-end="url(#d194d)"/>
<rect class="bx" x="165" y="208" width="150" height="48" rx="5"/><text class="mono" x="240" y="230" text-anchor="middle">softmax</text><text class="s mono m" x="240" y="246" text-anchor="middle">att (B,H,T,S)</text>
<path class="la" d="M240,176 V206" marker-end="url(#d194d)"/>
<rect class="bxa" x="310" y="208" width="150" height="48" rx="5"/><text class="mono" x="385" y="230" text-anchor="middle">v (B,H,S,D)</text><text class="s mono m" x="385" y="246" text-anchor="middle">bhsd</text>
<rect class="bxo" x="165" y="288" width="150" height="44" rx="5"/><text class="mono" x="240" y="308" text-anchor="middle">out (B,H,T,D)</text><text class="s mono m" x="240" y="324" text-anchor="middle">bhtd</text>
<path class="la" d="M240,256 V286" marker-end="url(#d194d)"/>
<path class="la" d="M385,256 C385,278 240,274 240,286" marker-end="url(#d194d)"/>
<text class="s m" x="20" y="352">a letter missing from the output is summed over</text>
</svg>
<figcaption>Same letters are the same axis: b and h stay as batch, d is contracted, t and s are kept. Each arrow is one einsum and one matmul.</figcaption>
</figure>

Batch rules matter when you go from einsum to matmul: `matmul` broadcasts leading batch dims, so `(5,1,3,4) @ (2,4,6)` gives `(5,2,3,6)`, while `bmm` on the same pair raises `RuntimeError`. `torch.einsum("...ij,...jk->...ik", a, b)` equals `torch.bmm(a, b)`. If `opt_einsum` is installed, einsum uses it to choose the contraction order (`torch.backends.opt_einsum` controls it); otherwise it contracts left to right, which is another reason to check shapes and timing on long chains.

The head split is the classic stride trap: `x` of shape `(B,T,H,Dh)` transposed to `(B,H,T,Dh)` is a view with strides `(96,4,12,1)` and is not contiguous. `reshape` back to `(B,T,H*Dh)` works (it may copy), but `view` raises `RuntimeError: view size is not compatible with input tensor's size and stride`. Either keep the tensor permuted and let matmul handle it, or call `.contiguous()` once and say so out loud.

## Drill 4: views, strides and memory

**Prompt:** explain why `x.t().view(-1)` fails but `x.t().reshape(-1)` works, without running it.

A tensor is a storage plus a storage offset, sizes and strides. `t()` swaps sizes and strides; it never moves data. `view` demands a layout that can be described as a contiguous walk with the new shape, and the transposed strides `(1,3)` cannot. `reshape` tries `view` first and falls back to a copy. Slicing is a view with a nonzero offset: `base[1:, 1:]` has `storage_offset() == 5`, a different `data_ptr`, the same underlying storage, and writes through to `base`.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Storage 0 to 5. The tensor t of shape 2 by 3 with strides 3 and 1. After transpose, shape 3 by 2 with strides 1 and 3, reading row-major as 0, 3, 1, 4, 2, 5. view cannot express that as a contiguous shape, so it raises. reshape copies into a new storage in that order.">
<defs><marker id="d194e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">view needs strides that fit; reshape copies</text>
<text class="s m" x="20" y="64">storage</text>
<rect class="bx" x="90" y="46" width="38" height="26"/><text class="mono" x="109" y="65" text-anchor="middle">0</text>
<rect class="bx" x="134" y="46" width="38" height="26"/><text class="mono" x="153" y="65" text-anchor="middle">1</text>
<rect class="bx" x="178" y="46" width="38" height="26"/><text class="mono" x="197" y="65" text-anchor="middle">2</text>
<rect class="bx" x="222" y="46" width="38" height="26"/><text class="mono" x="241" y="65" text-anchor="middle">3</text>
<rect class="bx" x="266" y="46" width="38" height="26"/><text class="mono" x="285" y="65" text-anchor="middle">4</text>
<rect class="bx" x="310" y="46" width="38" height="26"/><text class="mono" x="329" y="65" text-anchor="middle">5</text>
<text class="s m" x="50" y="104">t (2, 3)</text>
<text class="s m" x="50" y="122">strides (3, 1)</text>
<rect class="bx" x="50" y="130" width="46" height="30"/><text class="mono" x="73" y="150" text-anchor="middle">0</text>
<rect class="bx" x="96" y="130" width="46" height="30"/><text class="mono" x="119" y="150" text-anchor="middle">1</text>
<rect class="bx" x="142" y="130" width="46" height="30"/><text class="mono" x="165" y="150" text-anchor="middle">2</text>
<rect class="bx" x="50" y="160" width="46" height="30"/><text class="mono" x="73" y="180" text-anchor="middle">3</text>
<rect class="bx" x="96" y="160" width="46" height="30"/><text class="mono" x="119" y="180" text-anchor="middle">4</text>
<rect class="bx" x="142" y="160" width="46" height="30"/><text class="mono" x="165" y="180" text-anchor="middle">5</text>
<path class="ln" d="M200,160 H280" marker-end="url(#d194e)"/>
<text class="s m" x="240" y="152" text-anchor="middle">t()</text>
<text class="s m" x="300" y="104">t.t() (3, 2)</text>
<text class="s m" x="300" y="122">strides (1, 3)</text>
<rect class="bx" x="300" y="130" width="46" height="30"/><text class="mono" x="323" y="150" text-anchor="middle">0</text>
<rect class="bx" x="346" y="130" width="46" height="30"/><text class="mono" x="369" y="150" text-anchor="middle">3</text>
<rect class="bx" x="300" y="160" width="46" height="30"/><text class="mono" x="323" y="180" text-anchor="middle">1</text>
<rect class="bx" x="346" y="160" width="46" height="30"/><text class="mono" x="369" y="180" text-anchor="middle">4</text>
<rect class="bx" x="300" y="190" width="46" height="30"/><text class="mono" x="323" y="210" text-anchor="middle">2</text>
<rect class="bx" x="346" y="190" width="46" height="30"/><text class="mono" x="369" y="210" text-anchor="middle">5</text>
<text class="s wa" x="20" y="242">view(-1) would need 0,3,1,4,2,5 in storage order: no</text>
<text class="s ok" x="20" y="266">reshape(-1) copies: [0, 3, 1, 4, 2, 5]</text>
<text class="s m" x="20" y="296">transpose swaps sizes and strides; data never moves.</text>
<text class="s m" x="20" y="316">A copy is the price of a different logical order.</text>
</svg>
<figcaption>The transposed tensor is still one storage with swapped strides; view cannot express the new shape from that layout, so reshape copies.</figcaption>
</figure>

Two more layout facts. `unfold(dim, size, step)` is a sliding-window view: on `arange(10)`, `unfold(0, 4, 2)` gives shape `(4,4)` with strides `(2,1)` (rows `[0,1,2,3]`, `[2,3,4,5]`, ...), and an image patched with two unfolds equals the same tensor built by `as_strided((1,1,2,2,2,2), (16,16,8,2,4,1))`. Second, `is_contiguous()` is layout-specific: a channels-last `(N,C,H,W)` tensor has strides `(H*W*C, 1, W*C, C)`; for `(2,3,4,5)` that is `(60,1,15,3)`, so `is_contiguous()` is False while `is_contiguous(memory_format=torch.channels_last)` is True.

## Drill 5: reductions and numerics

**Prompt:** why does `x.exp() / x.exp().sum()` give `nan` for `x = [1000, 1001, 1002]` when `torch.softmax(x, 0)` is fine?

`exp(1000)` overflows float32 (max about `3.4e38`), so the numerator and the denominator are both `inf` and `inf / inf` is `nan`. Softmax subtracts the max first: `exp(x - max)` is at most `exp(0) = 1`, so nothing overflows. `logsumexp` is the same trick in log space, and its gradient is exactly the softmax.

```python
x = torch.tensor([1000., 1001., 1002.])
x.exp()                    # tensor([inf, inf, inf])
x.exp() / x.exp().sum()     # tensor([nan, nan, nan])
torch.softmax(x, 0)         # [0.0900, 0.2447, 0.6652]
torch.logsumexp(x, 0)       # 1002.4076 = max + log(sum(exp(x - max)))
m = x - x.max()
m.exp() / m.exp().sum()     # same as torch.softmax
```

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Naive softmax: exp of 1000, 1001, 1002 is infinity, the sum is infinity, and infinity divided by infinity is nan. Stable softmax: subtract the max to get minus 2, minus 1, 0; exp gives 0.135, 0.368, 1.000; sum 1.503; divide gives 0.090, 0.245, 0.665.">
<defs><marker id="d194f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">softmax: subtract the max first</text>
<text class="mono" x="20" y="48">x = [1000, 1001, 1002]</text>
<text class="s wa" x="20" y="78">naive</text>
<rect class="bx" x="20" y="88" width="200" height="28" rx="4"/><text class="mono" x="120" y="107" text-anchor="middle">exp: inf, inf, inf</text>
<rect class="bx" x="20" y="136" width="200" height="28" rx="4"/><text class="mono" x="120" y="155" text-anchor="middle">sum: inf</text>
<rect class="bxw" x="20" y="184" width="200" height="28" rx="4"/><text class="mono" x="120" y="203" text-anchor="middle">x / sum: nan</text>
<text class="s m" x="20" y="242">inf / inf is nan</text>
<path class="ln" d="M120,116 V134" marker-end="url(#d194f)"/>
<path class="ln" d="M120,164 V182" marker-end="url(#d194f)"/>
<text class="s ok" x="250" y="78">stable</text>
<rect class="bx" x="250" y="88" width="200" height="28" rx="4"/><text class="mono" x="350" y="107" text-anchor="middle">x - max: -2, -1, 0</text>
<rect class="bx" x="250" y="136" width="200" height="28" rx="4"/><text class="mono" x="350" y="155" text-anchor="middle">exp: .135, .368, 1.000</text>
<rect class="bx" x="250" y="184" width="200" height="28" rx="4"/><text class="mono" x="350" y="203" text-anchor="middle">sum: 1.503</text>
<rect class="bxo" x="250" y="232" width="200" height="28" rx="4"/><text class="mono" x="350" y="251" text-anchor="middle">.090, .245, .665</text>
<path class="ln" d="M350,116 V134" marker-end="url(#d194f)"/>
<path class="ln" d="M350,164 V182" marker-end="url(#d194f)"/>
<path class="ln" d="M350,212 V230" marker-end="url(#d194f)"/>
<text class="s m" x="250" y="284">torch.softmax does this for you;</text>
<text class="s m" x="250" y="302">logsumexp is the same in log space.</text>
</svg>
<figcaption>exp(1000) overflows to inf, and inf over inf is nan. Subtracting the max keeps every exponent at most 0, so the result is finite.</figcaption>
</figure>

Other reduction traps, all checked: `sum` on a bool tensor gives int64; `mean` on a Long tensor raises `mean(): could not infer output dtype ... Got: Long`, so cast first; `argmax` returns the first maximal index; `mean(dim=(1,2), keepdim=True)` keeps both dims as 1. Float32 addition is not exact: `torch.tensor([1e8, 1.0, -1e8]).sum()` is `0.0`, while the float64 sum and Python's float sum are both `1.0`; a million `0.1`s sum to `100000.0078125` in float32 versus `100000.00149...` in float64. Accumulate in float64 (or use `torch.sum(..., dtype=torch.float64)`) when the terms differ by many orders of magnitude.

One masking gotcha: softmax of a row that is entirely `-inf` is `nan`, because every exponent is 0 and the sum is 0. Use `torch.finfo(dtype).min` instead of `-inf` for fully-masked rows; the row then comes out uniform instead of `nan`. `F.cross_entropy(logits, target)` equals `F.nll_loss(F.log_softmax(logits, -1), target)` exactly (both `1.169846` on the example), which is why the fused version is preferred.

## Drill 6: autograd

**Prompt:** check a custom backward, then take a second derivative, then explain why an in-place change broke backward.

`gradcheck` compares your analytic backward with finite differences; it needs float64 (on float32 it raises `GradcheckError: Jacobian mismatch` after a warning), and `gradgradcheck` checks the second order. `create_graph=True` keeps the graph of the gradient so you can backward through it: for `x**3` at `x=2`, the first grad is `3x^2 = 12` and the second is `6x = 12`. `torch.func.jacrev`, `vjp` and `jvp` are the composable versions; `jacrev(torch.sin)(x)` equals `diag(cos(x))`.

```python
x = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
torch.autograd.gradcheck(lambda t: t.logsumexp(-1), (x,))  # True
x2 = torch.tensor([2.0], requires_grad=True)
g1 = torch.autograd.grad((x2 ** 3).sum(), x2, create_graph=True)[0]  # 12
g1.sum().backward()
x2.grad                                                      # 12 = 6x
```

Gradients accumulate into `.grad` on leaves (two `backward()` calls of `2*x` give `4.0`); zero them with `p.grad = None` or `optimizer.zero_grad(set_to_none=True)`. Non-leaf tensors keep no grad unless you call `retain_grad()`. `detach()` shares the same storage but has `requires_grad=False` and `grad_fn=None`.

The in-place error is a version-counter check. Every tensor has a `_version` that increments on in-place ops. If an op saved a tensor for backward and you mutate it later, backward raises `one of the variables needed for gradient computation has been modified by an inplace operation ... version 1 ... expected 0`. Using `.data` bypasses the counter (the version stays 0), so backward runs and can silently return wrong gradients; never use it. In-place on a leaf that requires grad raises `a leaf Variable that requires grad is being used in an in-place operation`. `torch.autograd.set_detect_anomaly(True)` adds a backward traceback for debugging (slower), and `torch.autograd.graph.saved_tensors_hooks` shows what each op keeps alive (for `a.exp() * 3`, it saves the `(3,4)` exp output).

## Drill 7: tooling

**Prompt:** you think your op is right and fast. What do you run, in what order?

1. **Values:** `torch.testing.assert_close(actual, expected)`. It checks `|actual - expected| <= atol + rtol * |expected|`, checks dtype and device by default (not stride), and has dtype-aware defaults: float32 `rtol=1.3e-6, atol=1e-5`; float64 `1e-7, 1e-7`; bfloat16 `1.6e-2, 1e-5`. Pass `equal_nan=True` when NaN means "same". Never compare tensors with `==`.
2. **Gradients:** `gradcheck` in float64, then `gradgradcheck` if the op is used twice.
3. **Speed:** `torch.utils.benchmark.Timer`. It warms up, fixes the thread count, synchronizes the accelerator, and takes replicates; report the median, not one run. On a 64x64 matmul here the median is about `4.2 us` (`3 measurements, 10000 runs per measurement, 1 thread` in the printed Measurement).
4. **Where the time goes:** `torch.profiler.profile(activities=[CPU])`, with `schedule(wait, warmup, active, repeat)` for long runs, `record_shapes=True`, `profile_memory=True`, `with_stack=True`, and `export_chrome_trace` for a timeline. A 256x256 matmul shows `aten::mm` at the top of the self-CPU table (the 2-D op is `mm`, not `addmm`).
5. **Same answer twice:** `torch.manual_seed(0)`, `torch.use_deterministic_algorithms(True)`, and on CUDA `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) set before CUDA init; also `torch.backends.cudnn.benchmark = False`. Determinism can cost speed and raises for ops with no deterministic kernel.

For shape-heavy code, `einops` makes the intent explicit: `rearrange(x, "b t h d -> b h t d")`, `reduce(x, "b t h d -> b t d", "mean")`, `repeat(x, "h w -> h w c", c=3)`. For graph pictures, `torchviz.make_dot(loss)` and `torchview.draw_graph(model, input_size=(2, 128), device="meta")` (meta device means no real memory). And when debugging shapes, print both the shape and the stride: `print(t.shape, t.stride(), t.is_contiguous())`.

## The single fact

Advanced PyTorch is one skill repeated: predict the shape, stride and dtype before you run, then let `assert_close`, `gradcheck`, `Timer` and the profiler decide whether your answer is actually right.

## Sources

1. PyTorch broadcasting semantics — https://docs.pytorch.org/docs/stable/notes/broadcasting.html
2. `torch.Tensor.expand` / `repeat` / `view` / `reshape` — https://docs.pytorch.org/docs/stable/tensor_view.html
3. `torch.Tensor.gather`, `scatter_`, `scatter_add_`, `index_add_` — https://docs.pytorch.org/docs/stable/generated/torch.gather.html
4. `torch.take_along_dim` and advanced indexing — https://docs.pytorch.org/docs/stable/generated/torch.take_along_dim.html
5. `torch.einsum` (ellipsis, contraction, opt_einsum) — https://docs.pytorch.org/docs/stable/generated/torch.einsum.html
6. `torch.matmul`, `torch.bmm`, `torch.tensordot` — https://docs.pytorch.org/docs/stable/generated/torch.matmul.html
7. ezyang, "PyTorch internals" (tensor = storage + sizes + strides) — https://blog.ezyang.com/2019/05/pytorch-internals/
8. `torch.unfold`, `as_strided`, `fold` — https://docs.pytorch.org/docs/stable/generated/torch.Tensor.unfold.html
9. Channels-last memory format tutorial — https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html
10. `torch.logsumexp`, `torch.softmax` — https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html
11. `torch.autograd.gradcheck` and `gradgradcheck` — https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html
12. `torch.func` whirlwind tour (vmap, grad, vjp, jvp, jacrev) — https://docs.pytorch.org/docs/stable/func.whirlwind_tour.html
13. Autograd in-place error explained (KFrank, PyTorch forum) — https://discuss.pytorch.org/t/runtimeerror-one-of-the-variables-needed-for-gradient-computation-has-been-modified-by-an-inplace-operation/171826
14. `torch.testing.assert_close` — https://docs.pytorch.org/docs/stable/testing.html
15. `torch.utils.benchmark` Timer — https://docs.pytorch.org/docs/stable/benchmark_utils.html
16. `torch.profiler` recipe and schedule — https://docs.pytorch.org/docs/stable/profiler.html
17. Reproducibility notes (deterministic algorithms, CUBLAS workspace) — https://docs.pytorch.org/docs/stable/notes/randomness.html
18. einops `rearrange`, `reduce`, `repeat` — https://einops.rocks/api/rearrange/
19. torchview (meta-device graph drawing) — https://github.com/mert-kurttutan/torchview
