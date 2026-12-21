# 044 — Broadcasting from Scratch

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Broadcasting: how NumPy treats arrays with different shapes during arithmetic. Trailing-dimensions equal or one → compatible. 0-strides under the hood. The memory caveat (VQ).

---

## Deep reads

### Source 1: NumPy Official — Broadcasting (docs)
**URL:** https://numpy.org/doc/stable/user/basics.broadcasting.html

- **Definition:** "Broadcasting describes how NumPy treats arrays with different shapes during arithmetic operations. Subject to certain constraints, the smaller array is 'broadcast' across the larger array so that they have compatible shapes."
- **The rule:** two dimensions are compatible when equal or one is 1. NumPy compares shapes from the right (trailing) to the left.
- Missing dims = size 1. Result has the same number of dims as the largest input.
- **A scalar is conceptually stretched** — but NumPy uses the value directly without copying. "The stretching analogy is only conceptual."
- **Memory warning:** "There are cases where broadcasting is a bad idea because it leads to inefficient use of memory that slows computation." The VQ example: 5x1x3 codes × 10x3 obs → large 5x10x3 intermediate. Real Python loop around 2D op is better.
- [checked]

### Source 2: NumPy Official — Copies and Views
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- Broadcasting does not copy operands (stretching is conceptual). The output array is new; operands are not copied.
- [checked]

### Source 3: NumPy Official — ufuncs Broadcasting
**URL:** https://numpy.org/doc/stable/reference/ufuncs.html

- 0-strides mechanism: ufunc steps "do not step" on the size-1 dimension.
- [checked]

### Source 4: NumPy Official — Indexing Broadcasting
**URL:** https://numpy.org/doc/stable/reference/arrays.indexing.html

- Index-array broadcasting; `np.ix_` diagonal vs cross-product.
- [checked]

### Source 5: SciPy Lectures — Advanced NumPy Broadcasting
**URL:** https://scipy-lectures.org/...

- Broadcasting via `as_strided` and 0-strides.
- [checked]

### Source 6: Paperspace — NumPy Internals: Strides
**URL:** https://blog.paperspace.com/

- Strides, reshape/transpose views, fancy-index copies, benchmarks.
- [checked]

### Source 7: Fabien Maussion — Indexing, ufuncs, Broadcasting
**URL:** https://... (university course, CC BY 4.0)

- ufuncs + broadcasting, row-major layout, views/copies table.
- [checked]

### Source 8: Heinzelmensch — Vectorization and Broadcasting
**URL:** https://... (personal blog)

- ML examples, confusion matrix from interview, softmax gradient.
- [checked]

### Source 9: Coverage Index
**URL:** cross-reference

- Topic-coverage matrix, 5 canonical facts.
- [checked]

---

## The Broadcasting Rule

```
Two dims are compatible when:
  1. They are equal, OR
  2. One of them is 1

Compare right-to-left (trailing dims first).
Missing dims are assumed 1.
```

Example: (5, 3) + (3,) → (5, 3).
Example: (5, 3) + (5, 1) → (5, 3).
Example: (3,) + (5,) → **ValueError**.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three shape checks lined up from the right: (5,3) with (3,) gives (5,3); (5,3) with (5,1) gives (5,3); (3,) with (5,) fails with ValueError."><title>Three shape checks lined up from the right: (5,3) with (3,) gives (5,3); (5,3) with (5,1) gives (5,3); (3,) with (5,) fails with ValueError.</title><desc>Shapes are compared from the last dimension; a missing dimension counts as 1, a 1 stretches, and 3 against 5 is an error.</desc>
<defs><marker id="d061a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Line up shapes from the right</text>
<text class="mono" x="20" y="58">A</text><rect class="bx" x="56" y="40" width="44" height="26" rx="3"/><text class="mono" x="78" y="58" text-anchor="middle">5</text><rect class="bx" x="104" y="40" width="44" height="26" rx="3"/><text class="mono" x="126" y="58" text-anchor="middle">3</text><text class="mono" x="20" y="90">B</text><rect class="bx dash" x="56" y="72" width="44" height="26" rx="3"/><text class="mono m" x="78" y="90" text-anchor="middle">1</text><rect class="bx" x="104" y="72" width="44" height="26" rx="3"/><text class="mono" x="126" y="90" text-anchor="middle">3</text><path class="ln" d="M156,69 H190" marker-end="url(#d061a)"/><rect class="bxo" x="196" y="56" width="44" height="26" rx="3"/><text class="mono" x="218" y="74" text-anchor="middle">5</text><rect class="bxo" x="244" y="56" width="44" height="26" rx="3"/><text class="mono" x="266" y="74" text-anchor="middle">3</text><text class="s" x="316" y="60">last: 3 = 3</text><text class="s m" x="316" y="84">next: missing → 1</text><text class="mono" x="20" y="148">A</text><rect class="bx" x="56" y="130" width="44" height="26" rx="3"/><text class="mono" x="78" y="148" text-anchor="middle">5</text><rect class="bx" x="104" y="130" width="44" height="26" rx="3"/><text class="mono" x="126" y="148" text-anchor="middle">3</text><text class="mono" x="20" y="180">B</text><rect class="bx" x="56" y="162" width="44" height="26" rx="3"/><text class="mono" x="78" y="180" text-anchor="middle">5</text><rect class="bxa" x="104" y="162" width="44" height="26" rx="3"/><text class="mono" x="126" y="180" text-anchor="middle">1</text><path class="ln" d="M156,159 H190" marker-end="url(#d061a)"/><rect class="bxo" x="196" y="146" width="44" height="26" rx="3"/><text class="mono" x="218" y="164" text-anchor="middle">5</text><rect class="bxo" x="244" y="146" width="44" height="26" rx="3"/><text class="mono" x="266" y="164" text-anchor="middle">3</text><text class="s" x="316" y="150">last: 1 stretches</text><text class="s m" x="316" y="174">next: 5 = 5</text><text class="mono" x="20" y="238">A</text><rect class="bxw" x="104" y="220" width="44" height="26" rx="3"/><text class="mono" x="126" y="238" text-anchor="middle">3</text><text class="mono" x="20" y="270">B</text><rect class="bxw" x="104" y="252" width="44" height="26" rx="3"/><text class="mono" x="126" y="270" text-anchor="middle">5</text><path class="ln" d="M156,249 H190" marker-end="url(#d061a)"/><rect class="bxw" x="196" y="236" width="92" height="26" rx="3"/><text class="s wa" x="242" y="254" text-anchor="middle">ValueError</text><text class="s" x="316" y="240">last: 3 ≠ 5</text><text class="s m" x="316" y="264">neither is 1</text>
</svg>
<figcaption>Shapes are compared from the last dimension; a missing dimension counts as 1, a 1 stretches, and 3 against 5 is an error.</figcaption>
</figure>

## The Mechanism

**0-strides.** The ufunc step machinery does not step on the size-1 dimension. The value is reused without copying (data buffer stays). This is why broadcasting doesn't copy operands.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A buffer of three values b0 b1 b2 is viewed as a 5 by 3 array. Every row starts at byte 0, so the row stride is 0 and the column stride is 8 bytes for float64."><title>A buffer of three values b0 b1 b2 is viewed as a 5 by 3 array. Every row starts at byte 0, so the row stride is 0 and the column stride is 8 bytes for float64.</title><desc>The broadcast view has row stride 0, so all five rows read the same three values and nothing is copied.</desc>
<defs><marker id="d061b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">(3,) seen as (5, 3): one buffer</text>
<text class="s m" x="20" y="56">memory</text>
<rect class="bxa" x="110" y="36" width="50" height="30" rx="0"/><text class="mono" x="135" y="56" text-anchor="middle">b0</text>
<rect class="bxa" x="160" y="36" width="50" height="30" rx="0"/><text class="mono" x="185" y="56" text-anchor="middle">b1</text>
<rect class="bxa" x="210" y="36" width="50" height="30" rx="0"/><text class="mono" x="235" y="56" text-anchor="middle">b2</text>
<rect class="bx" x="110" y="100" width="50" height="30" rx="0"/><text class="mono" x="135" y="120" text-anchor="middle">b0</text><rect class="bx" x="160" y="100" width="50" height="30" rx="0"/><text class="mono" x="185" y="120" text-anchor="middle">b1</text><rect class="bx" x="210" y="100" width="50" height="30" rx="0"/><text class="mono" x="235" y="120" text-anchor="middle">b2</text><text class="s m" x="290" y="120">row starts at byte 0</text><rect class="bx" x="110" y="130" width="50" height="30" rx="0"/><text class="mono" x="135" y="150" text-anchor="middle">b0</text><rect class="bx" x="160" y="130" width="50" height="30" rx="0"/><text class="mono" x="185" y="150" text-anchor="middle">b1</text><rect class="bx" x="210" y="130" width="50" height="30" rx="0"/><text class="mono" x="235" y="150" text-anchor="middle">b2</text><text class="s m" x="290" y="150">row starts at byte 0</text><rect class="bx" x="110" y="160" width="50" height="30" rx="0"/><text class="mono" x="135" y="180" text-anchor="middle">b0</text><rect class="bx" x="160" y="160" width="50" height="30" rx="0"/><text class="mono" x="185" y="180" text-anchor="middle">b1</text><rect class="bx" x="210" y="160" width="50" height="30" rx="0"/><text class="mono" x="235" y="180" text-anchor="middle">b2</text><text class="s m" x="290" y="180">row starts at byte 0</text><rect class="bx" x="110" y="190" width="50" height="30" rx="0"/><text class="mono" x="135" y="210" text-anchor="middle">b0</text><rect class="bx" x="160" y="190" width="50" height="30" rx="0"/><text class="mono" x="185" y="210" text-anchor="middle">b1</text><rect class="bx" x="210" y="190" width="50" height="30" rx="0"/><text class="mono" x="235" y="210" text-anchor="middle">b2</text><text class="s m" x="290" y="210">row starts at byte 0</text><rect class="bx" x="110" y="220" width="50" height="30" rx="0"/><text class="mono" x="135" y="240" text-anchor="middle">b0</text><rect class="bx" x="160" y="220" width="50" height="30" rx="0"/><text class="mono" x="185" y="240" text-anchor="middle">b1</text><rect class="bx" x="210" y="220" width="50" height="30" rx="0"/><text class="mono" x="235" y="240" text-anchor="middle">b2</text><text class="s m" x="290" y="240">row starts at byte 0</text>
<path class="la" d="M96,100 V250"/>
<path class="la" d="M96,100 V51 H106" marker-end="url(#d061b)"/>
<text class="s ac" x="20" y="170">all 5</text><text class="s ac" x="20" y="188">rows</text>
<text class="mono s" x="20" y="282">strides = (0, 8): row step 0, column step 8 bytes</text>
</svg>
<figcaption>The broadcast view has row stride 0, so all five rows read the same three values and nothing is copied.</figcaption>
</figure>

## The Output

The output array of a broadcast op is new; operands are not copied. This is the key performance story: no memory allocation for the expanded operand.

## The Memory Caveat

**Broadcasting is not free.** The VQ example: a 5x1x3 array and a 10x3 array → 5x10x3 intermediate (150 values) where 15 would suffice. A Python loop around the 2D op is better.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Broadcasting the whole VQ problem makes one 5 by 10 by 3 intermediate of 150 values. A loop over the 10 observations makes a 5 by 3 intermediate of 15 values each time."><title>Broadcasting the whole VQ problem makes one 5 by 10 by 3 intermediate of 150 values. A loop over the 10 observations makes a 5 by 3 intermediate of 15 values each time.</title><desc>One broadcast holds all 150 values at once; the loop only ever holds 15.</desc>
<text class="h" x="20" y="24">Broadcast at once</text>
<rect class="bxw" x="20" y="44" width="180" height="120" rx="0"/><path class="gr" d="M32,44 V164 M44,44 V164 M56,44 V164 M68,44 V164 M80,44 V164 M92,44 V164 M104,44 V164 M116,44 V164 M128,44 V164 M140,44 V164 M152,44 V164 M164,44 V164 M176,44 V164 M188,44 V164 M20,56 H200 M20,68 H200 M20,80 H200 M20,92 H200 M20,104 H200 M20,116 H200 M20,128 H200 M20,140 H200 M20,152 H200"/>
<text class="mono s wa" x="20" y="186">(5, 10, 3) = 150 values</text>
<text class="h" x="280" y="24">Loop over 10 obs</text>
<rect class="bxo" x="280" y="44" width="36" height="60" rx="0"/><path class="gr" d="M292,44 V104 M304,44 V104 M280,56 H316 M280,68 H316 M280,80 H316 M280,92 H316"/>
<text class="mono s ok" x="330" y="70">(5, 3) = 15 values</text>
<text class="s m" x="330" y="92">new each step</text>
<text class="s" x="280" y="186">10 steps, 15 at a time</text>
</svg>
<figcaption>One broadcast holds all 150 values at once; the loop only ever holds 15.</figcaption>
</figure>

## Broadcasting + Indexing

- Index-array broadcasting: advanced indexing with arrays of different shapes.
- `np.ix_`: cross-product. Multiple boolean masks → diagonal pairing only (via nonzero).
- 043 will cover `np.where`.

## The Three Forms of Indexing

1. Basic slicing → view
2. Integer array indexing → copy
3. Boolean mask → copy (≡ integer via nonzero)

Broadcasting lives across all three.

## What is still missing

- The VQ example full walk-through
- Broadcasting in `np.einsum`
- Broadcasting in JAX/TensorFlow (XLA)
- Broadcast in `np.where`

## Next targets

- 045: np.where from Scratch (if in tree)
- 046: Next NumPy subtopic

---

<!-- Continue appending research findings as we go -->
