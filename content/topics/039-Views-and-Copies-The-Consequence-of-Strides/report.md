# 039 — Views and Copies — The Consequence of Strides

**Part:** Python & Scientific Computing > NumPy & the ndarray
**Status:** done
**Started:** 2026-10-23
**Notes:** 20 one-per-source files in notes/
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Views vs copies: when NumPy copies and when it doesn't. The consequence of strides. reshape(), transpose(), slicing as views. The danger of shared views (aliasing bugs), and the performance upside.

## The Core Story — one explanation

A NumPy array is two things: a **data buffer** (contiguous bytes) and **metadata** (shape, dtype, strides, offset). A **view** is a new metadata object pointing at the same buffer — cheap, instant, and changes to the view *mutate the original*. A **copy** is a new buffer — expensive (O(n) time and memory), and changes to the copy never touch the original.

The real question is never "does this operation make a view?" — it is "can the selected elements be described as a start + a stride per axis?" If yes, NumPy makes a view. If no (scattered elements), it must copy. Strides are free. Copies are expensive.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="a = np.arange(6). v = a[1:4] is a view: a new header pointing 8 bytes into a&#x27;s buffer. c = a[[1, 2, 3]] is a copy with its own new buffer. Writing v[0] = 99 changes a[1]; writing c[0] = 99 leaves a unchanged."><title>a = np.arange(6). v = a[1:4] is a view: a new header pointing 8 bytes into a's buffer. c = a[[1, 2, 3]] is a copy with its own new buffer. Writing v[0] = 99 changes a[1]; writing c[0] = 99 leaves a unchanged.</title><desc>A view is a new header on the same bytes, so writes show up in the original; a copy owns new bytes, so writes stay local.</desc>
<defs><marker id="d052am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d052am1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d052am2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">a = np.arange(6)  (int64)</text>
<rect class="bx" x="20" y="40" width="150" height="44" rx="5"/>
<text class="s" x="95" y="58.2" text-anchor="middle">a</text>
<text class="s" x="95" y="74.2" text-anchor="middle">owns data</text>
<path class="ln" d="M170,62 H216" marker-end="url(#d052am0)"/>
<rect class="bx" x="220" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="240" y="66.9" text-anchor="middle">0</text>
<rect class="bxa" x="260" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="280" y="66.9" text-anchor="middle">1</text>
<rect class="bxa" x="300" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="320" y="66.9" text-anchor="middle">2</text>
<rect class="bxa" x="340" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="360" y="66.9" text-anchor="middle">3</text>
<rect class="bx" x="380" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="400" y="66.9" text-anchor="middle">4</text>
<rect class="bx" x="420" y="45" width="40" height="34" rx="0"/>
<text class="mono" x="440" y="66.9" text-anchor="middle">5</text>
<rect class="bxa" x="20" y="118" width="150" height="44" rx="5"/>
<text class="s" x="95" y="136.2" text-anchor="middle">v = a[1:4]</text>
<text class="s" x="95" y="152.2" text-anchor="middle">view, base: a</text>
<path class="la" d="M170,140 H280 V82" marker-end="url(#d052am1)"/>
<text class="s ac" x="296" y="130">starts at byte 8,</text>
<text class="s ac" x="296" y="148">same bytes, no copy</text>
<rect class="bxw" x="20" y="190" width="150" height="44" rx="5"/>
<text class="s" x="95" y="208.2" text-anchor="middle">c = a[[1, 2, 3]]</text>
<text class="s" x="95" y="224.2" text-anchor="middle">copy, base: None</text>
<path class="lw" d="M170,212 H216" marker-end="url(#d052am2)"/>
<rect class="bxw" x="220" y="195" width="40" height="34" rx="0"/>
<text class="mono" x="240" y="216.9" text-anchor="middle">1</text>
<rect class="bxw" x="260" y="195" width="40" height="34" rx="0"/>
<text class="mono" x="280" y="216.9" text-anchor="middle">2</text>
<rect class="bxw" x="300" y="195" width="40" height="34" rx="0"/>
<text class="mono" x="320" y="216.9" text-anchor="middle">3</text>
<text class="s wa" x="348" y="217">new 24 bytes</text>
<text class="s ac" x="20" y="268">v[0] = 99  →  a[1] becomes 99</text>
<text class="s ok" x="20" y="290">c[0] = 99  →  a does not change</text>
</svg>
<figcaption>A view is a new header on the same bytes, so writes show up in the original; a copy owns new bytes, so writes stay local.</figcaption>
</figure>

## Verified source list (20, one-per-source, all deep-read)

### Official NumPy (authoritative, highest trust)

1. **[numpy.org/doc — Copies and views](notes/01-numpy-docs-copies-and-views.md)** — "basic indexing always creates views. Advanced indexing, on the other hand, always creates copies." `reshape` creates a view where possible, copy otherwise. `ravel` returns a contiguous flattened view; `flatten` always returns a flattened copy. `base` tells a view from a copy. Weak: no strides explainer, no memory-leak warning.
2. **[numpy.org/doc — Indexing on ndarrays](notes/02-numpy-docs-indexing.md)** — "All arrays generated by basic slicing are always views of the original array." WARN: extracting a small portion from a large array keeps the big array alive in memory until the slice is GC'd — **the canonical memory-leak warning**. Weak: doesn't say *why*.
3. **[numpy.org/doc — Internal organization](notes/03-numpy-docs-internal-organization.md)** — the data buffer + metadata list (size, offset, dimensions, **stride**, byte order, read-only, dtype, C/F order). "Changing the shape of the array can be changed very easily without changing anything in the data buffer or any data copying at all." **Reference counting of data buffers** — "Simply doing away with the original array object will not remove the data buffer if other views of it still exist." This is the leak mechanism.
4. **[numpy.org/doc — ndarray.view](notes/07-numpy-ndarray-view-base-docs.md)** — `c = a.view()` → `c.base is a`, `c.flags.owndata` is False. dtype views reinterpret bytes. Edge: changing dtype size requires contiguous last axis. Weak: no reshape-failure example.
5. **[numpy.org/doc — ndarray.base](notes/07-numpy-ndarray-view-base-docs.md)** — "Base object if memory is from some other object." `x = array([1,2,3,4])` → `x.base is None`. `y = x[2:]` → `y.base is x`.
6. **[numpy.org/doc — Quickstart: Copies and views](notes/16-numpy-quickstart-copies-views.md)** — the three cases (no copy, view, deep copy). **Critical exact quote**: "Sometimes copy should be called after slicing if the original array is not required anymore... `b = a[:100].copy()`. `del a` → the memory of `a` can be released. If `b = a[:100]` is used instead, `a` is referenced by `b` and will persist in memory even if `del a` is executed." This is the canonical memory-leak citation. Weak: no mechanics.
7. **[numpy.org/doc — ndarray.reshape](notes/19-official-numpy-reshape-doc.md)** — `numpy.reshape(a, /, shape, order='C', *, copy=None)`: "a new view object if possible; otherwise, it will be a copy." `copy=True` forces copy; `copy=False` raises on failure. Word choice: `copy` introduced in NumPy 2.x to let users *enforce* behavior.

### SciPy Cookbook + community (the lived-in explanation)

8. **[scipy-cookbook.readthedocs.io — Views versus copies](notes/04-scipy-cookbook-views-vs-copies.md)** — *the classic*. Views defined as "another way of viewing the data." **Rule of thumb**: "the viewed elements can be addressed with offsets, strides, and counts." Duplicate explaining: `a[1::3]` is a view. **Dtype views**: `b.view('int32')` reinterprets bytes — modifying the view modifies the original (`b` becomes [1, 1, 3, 3...]). **FAQ #1**: fancy indexing is NOT a view because it cannot be expressed as a slice (e.g. `a[[3,1,1]]` repeats an index). **FAQ #2 — the lvalue trap**: `a[[1,2]] = 100` appears to update `a` and mutate the original — but that is `__setitem__` in-place, no object created. The copy only appears in `c1 = a[[1,2]]` **then** `c1[:] = 100`. **Rule**: "in the context of lvalue indexing, no view or copy of the array is created." Weak: old code, no `shares_memory()`.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="On a = np.arange(10), a[1::3] picks items 1, 4, 7: start 1 and a fixed step of 3, so it is a view. a[[3, 1, 1]] picks 3, then goes back to 1, then repeats 1: no single start and step fits, so NumPy copies."><title>On a = np.arange(10), a[1::3] picks items 1, 4, 7: start 1 and a fixed step of 3, so it is a view. a[[3, 1, 1]] picks 3, then goes back to 1, then repeats 1: no single start and step fits, so NumPy copies.</title><desc>If the picked items fit one start and one fixed step, NumPy can make a view; jumping back or repeating needs a copy.</desc>
<defs><marker id="d052bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d052bm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d052bm2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="22">a[1::3]</text>
<rect class="bx" x="20" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="42" y="84.9" text-anchor="middle">0</text>
<rect class="bxa" x="64" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="86" y="84.9" text-anchor="middle">1</text>
<rect class="bx" x="108" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="130" y="84.9" text-anchor="middle">2</text>
<rect class="bx" x="152" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="174" y="84.9" text-anchor="middle">3</text>
<rect class="bxa" x="196" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="218" y="84.9" text-anchor="middle">4</text>
<rect class="bx" x="240" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="262" y="84.9" text-anchor="middle">5</text>
<rect class="bx" x="284" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="306" y="84.9" text-anchor="middle">6</text>
<rect class="bxa" x="328" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="350" y="84.9" text-anchor="middle">7</text>
<rect class="bx" x="372" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="394" y="84.9" text-anchor="middle">8</text>
<rect class="bx" x="416" y="64" width="44" height="32" rx="0"/>
<text class="mono" x="438" y="84.9" text-anchor="middle">9</text>
<path class="la" d="M88,62 Q152.0,30 216,62" marker-end="url(#d052bm1)"/>
<text class="s ac" x="152" y="40" text-anchor="middle">+3</text>
<path class="la" d="M220,62 Q284.0,30 348,62" marker-end="url(#d052bm1)"/>
<text class="s ac" x="284" y="40" text-anchor="middle">+3</text>
<text class="s ac" x="20" y="118">start 1, step 3 → view: [1, 4, 7]</text>
<text class="h mono" x="20" y="156">a[[3, 1, 1]]</text>
<rect class="bx" x="20" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="42" y="226.9" text-anchor="middle">0</text>
<rect class="bxw" x="64" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="86" y="226.9" text-anchor="middle">1</text>
<rect class="bx" x="108" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="130" y="226.9" text-anchor="middle">2</text>
<rect class="bxw" x="152" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="174" y="226.9" text-anchor="middle">3</text>
<rect class="bx" x="196" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="218" y="226.9" text-anchor="middle">4</text>
<rect class="bx" x="240" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="262" y="226.9" text-anchor="middle">5</text>
<rect class="bx" x="284" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="306" y="226.9" text-anchor="middle">6</text>
<rect class="bx" x="328" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="350" y="226.9" text-anchor="middle">7</text>
<rect class="bx" x="372" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="394" y="226.9" text-anchor="middle">8</text>
<rect class="bx" x="416" y="206" width="44" height="32" rx="0"/>
<text class="mono" x="438" y="226.9" text-anchor="middle">9</text>
<path class="lw" d="M170,204 Q130,172 90,204" marker-end="url(#d052bm2)"/>
<text class="s wa" x="130" y="182" text-anchor="middle">back</text>
<text class="s wa" x="174" y="256" text-anchor="middle">1st</text>
<text class="s wa" x="86" y="256" text-anchor="middle">2nd, 3rd</text>
<text class="s wa" x="20" y="284">goes back and repeats → copy: [3, 1, 1]</text>
</svg>
<figcaption>If the picked items fit one start and one fixed step, NumPy can make a view; jumping back or repeating needs a copy.</figcaption>
</figure>

9. **[stackoverflow 47181092 — Views vs copy by slicing](notes/10-stackoverflow-views-vs-copy-by-slicing.md)** — two interactive chains: `a[0:3:2, :][:, [0, 2]] = 100` works, `a[:, [0, 2]][0:3:2, :] = 0` does not — proven in two steps (b = a[...]; b[:] = 100; a unchanged → copy was created). Maltimore: "the accepted answer by John Zwinck is false" — a column slice *can* be a view with non-trivial stride (contiguous in-memory stride: rows are; columns are scattered). The precise rule: "Whether a view or a copy is created is determined by whether the indexing can be represented as a slice." Weak: Stack Overflow snippets only (403).
10. **[stackoverflow 79255394 — Mixed advanced+slicing](notes/13-stackoverflow-mixed-advanced-slice-indexing.md)** — `y = x[:2, [0, 2]]` is a copy, but **`y.base is not None`** — because NumPy reorders advanced indices first, transposes back, and the transpose creates an intermediate object. `np.shares_memory(x, y)` is False. Examples: `x[:, [1],[1],[1]].base` non-None; `x[1, :, [1], :]` is None (integer index treated as advanced, non-consecutive).
11. **[numpy issue 26321](notes/17-numpy-issue-26321-mixed-advanced-basic.md)** — the ambiguity is real at core dev level. richardj-smallstep: "y is not a copy of data but view because it has non-None y.base." Community member found it: NumPy's `mapping.c` "puts all advanced indices first and transposes them back" — the transpose creates a new array whose base is the transposed copy. **seberg (core dev)**: "No, a copy was made (check with np.may_share_memory). What is returned is simply a view into that copy." Plans to fix docs: "I don't think we should add too much there (since it might be more confusing than helpful)."
12. **[stackoverflow 36787025 — `a += a.T`](notes/14-stackoverflow-plus-equals-transpose-aliasing.md)** — **THE aliasing story**: `a += a.T` produces a non-symmetric matrix because the in-place operator writes into `a`'s buffer while `a.T` reads from it ("the in-place operator will change the values as it goes, and then those changed values will be used where you were actually intending for the original value to be used"). Small arrays (≤90x90) work (cache line); ≥91x91 breaks (blocking loops). Fix: `a = a + a.T` or `a += np.array(a.T)`.

### Teaching books (best explanations of *why*)

13. **[aaltoscicomp.python-for-scicomp — Advanced NumPy](notes/06-aaltoscicomp-advanced-numpy.md)** — best "why" source. **Everything is a flat 1D buffer**. Strides: `(64, 8)` for (4, 8) int64 — bytes per dim. Transpose 1600 MB in nanoseconds: strides swap (160000, 8) → (8, 160000). **The exact trap**: `a.T.reshape(40000, 5000)` **copies** (takes seconds) — data laid out column-by-column, flattened row-first requires gathering scattered values; no single stride works. 2×3 example produces [1, 4, 2, 5, 3, 6] with a copy. **Warning**: "When you create a large array and select only a portion of it, the large array will stay in memory if a view was created!" Weak: no `shares_memory()`, no fancy-indexing table.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="a = [[1,2,3],[4,5,6]] int64 is stored 1 2 3 4 5 6 at bytes 0 to 40. a.T reads 1,4 / 2,5 / 3,6. Flattening a.T row by row needs bytes 0, 24, 8, 32, 16, 40: the jumps go +24, -16, +24, -16, +24, which is not one stride, so reshape copies into a new buffer 1 4 2 5 3 6."><title>a = [[1,2,3],[4,5,6]] int64 is stored 1 2 3 4 5 6 at bytes 0 to 40. a.T reads 1,4 / 2,5 / 3,6. Flattening a.T row by row needs bytes 0, 24, 8, 32, 16, 40: the jumps go +24, -16, +24, -16, +24, which is not one stride, so reshape copies into a new buffer 1 4 2 5 3 6.</title><desc>a.T is free, but reading it row by row jumps forward and back in memory; no single stride fits, so reshape must copy.</desc>
<defs><marker id="d052cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d052cm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">a.T.reshape(6) with a = [[1,2,3],[4,5,6]]</text>
<text class="s m" x="20" y="48">buffer of a</text>
<rect class="bx" x="120" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="148" y="51.9" text-anchor="middle">1</text>
<text class="s m" x="148" y="80" text-anchor="middle">0</text>
<rect class="bx" x="176" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="204" y="51.9" text-anchor="middle">2</text>
<text class="s m" x="204" y="80" text-anchor="middle">8</text>
<rect class="bx" x="232" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="260" y="51.9" text-anchor="middle">3</text>
<text class="s m" x="260" y="80" text-anchor="middle">16</text>
<rect class="bx" x="288" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="316" y="51.9" text-anchor="middle">4</text>
<text class="s m" x="316" y="80" text-anchor="middle">24</text>
<rect class="bx" x="344" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="372" y="51.9" text-anchor="middle">5</text>
<text class="s m" x="372" y="80" text-anchor="middle">32</text>
<rect class="bx" x="400" y="32" width="56" height="30" rx="0"/>
<text class="mono" x="428" y="51.9" text-anchor="middle">6</text>
<text class="s m" x="428" y="80" text-anchor="middle">40</text>
<text class="s m" x="20" y="80">byte</text>
<text class="s" x="20" y="118">a.T rows: [1,4] [2,5] [3,6]; strides (8, 24)</text>
<text class="s m" x="20" y="152">wanted order</text>
<rect class="bxw" x="120" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="148" y="155.9" text-anchor="middle">1</text>
<text class="s m mono" x="148" y="184" text-anchor="middle">0</text>
<rect class="bxw" x="176" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="204" y="155.9" text-anchor="middle">4</text>
<text class="s m mono" x="204" y="184" text-anchor="middle">24</text>
<rect class="bxw" x="232" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="260" y="155.9" text-anchor="middle">2</text>
<text class="s m mono" x="260" y="184" text-anchor="middle">8</text>
<rect class="bxw" x="288" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="316" y="155.9" text-anchor="middle">5</text>
<text class="s m mono" x="316" y="184" text-anchor="middle">32</text>
<rect class="bxw" x="344" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="372" y="155.9" text-anchor="middle">3</text>
<text class="s m mono" x="372" y="184" text-anchor="middle">16</text>
<rect class="bxw" x="400" y="136" width="56" height="30" rx="0"/>
<text class="mono" x="428" y="155.9" text-anchor="middle">6</text>
<text class="s m mono" x="428" y="184" text-anchor="middle">40</text>
<text class="s m" x="20" y="184">from byte</text>
<text class="s wa" x="176" y="206" text-anchor="middle">+24</text>
<text class="s wa" x="232" y="206" text-anchor="middle">−16</text>
<text class="s wa" x="288" y="206" text-anchor="middle">+24</text>
<text class="s wa" x="344" y="206" text-anchor="middle">−16</text>
<text class="s wa" x="400" y="206" text-anchor="middle">+24</text>
<text class="s m" x="20" y="206">jump</text>
<text class="s wa" x="20" y="238">no single stride → reshape copies:</text>
<text class="s" x="20" y="262">new buffer 1 4 2 5 3 6, shares no bytes with a</text>
</svg>
<figcaption>a.T is free, but reading it row by row jumps forward and back in memory; no single stride fits, so reshape must copy.</figcaption>
</figure>

14. **[ipython-books.github.io — Internals to avoid copying](notes/11-ipython-books-internals-numpy-copy.md)** — **real measurements**: `a *= 2` = 4.85 ms vs `b = a * 2` = 7.7 ms (10M elements, ~40% faster in-place). `a[i:j]` are views; modifying them with in-place operations changes the original array. Weak: arithmetic-only.
15. **[elNouracademy.org — Views and Copies](notes/08-elnour-academy-views-copies.md)** — one of the clearest modern expositions. "The difference between a view and a copy is therefore about storage ownership, not whether two arrays currently print the same numbers." **Object vs buffer**: `a = arr` (same object), `a = arr[1:4, 1:3]` (new object, same buffer). **Stepped slices are views too**: "A stepped slice can address every second row or column by changing its strides." **Nested views**: a view of a view points to the "ultimate owner". **Five common beginner mistakes** listed explicitly. Full program with invariants: `np.shares_memory`, `np.array_equal`. Weak: no benchmark numbers.
16. **[datascience.chaicode.com — Views, copies and shared memory](notes/05-datascience-labs-views-copies.md)** — "Slicing a two-gigabyte array costs nothing because nothing moves." **Operation table**: views (`a[1:3]`, `a[:, ::2]`, `a.T`, `a.reshape`, `a.ravel()`, `a[np.newaxis]`) vs copies (`a[[0, 2]]`, `a[a > 5]`, `a.flatten()`, `a.astype()`, `a + 0`, `np.sort`). **`ravel` is the interesting one**: view when contiguous, quietly copies when not. **` exits that matter` check list**: `np.shares_memory(a, b)` exact, `np.may_share_memory(a, b)` fast-and-errs-on-maybe, `b.base is None`, `b.flags.owndata`. **The `.base` wrinkle** (best statement): "It points at the ultimate owner of the memory, not necessarily the array you sliced. Because `a = np.arange(12).reshape(3, 4)` is itself a view of the array arange produced, `w.base is a` → False, but `w.base is a.base` → True." **Working safely**: `x -= x.mean()` (writes into view → parent changed) vs `x = x - x.mean()` (rebinds to new array). Weak: no fancy-indexing trap.
17. **[vizlearn.in — Views versus Copies](notes/15-vizlearn-views-vs-copies.md)** — "Understanding views and copies is the single most important thing for writing correct NumPy code." Operates three reasons: correctness (writing changes original), memory (copies double it), performance (views instant, copies O(n)). Runnable experiment with 11 cases measured by `np.shares_memory`. Weak: smaller site, no author info.

### Secondary/synthetic (use as citation, not foundation)

18. **[geeksforgeeks.org — NumPy Interview Questions](notes/09-geeksforgeeks-interview-questions.md)** — interview framing: view vs copy; `=` vs `.view()` vs `.copy()`. **CARE**: it says views "created using .view()" — misleading; slicing more commonly creates views. Secondary only.
19. **[devcamp.com — Copy Function](notes/20-devcamp-copy-function-tutorial.md)** — tutorial-style demo of `=`, slice (view), and `.copy()`. Mislabels views as "shallow copy" (NumPy views are not Python shallow copies). Use as teaching illustration, not foundation.

## The Two Paths (table, verified against multiple sources)

| Operation | View? | Why |
|---|---|---|
| Slicing `a[0:2]` | Yes | start + stride change only |
| One index `a[0]` | Yes | basic indexing (docs) |
| Transpose `a.T` | Yes | stride swap |
| Reshape (contiguous) | Yes | stride change |
| `a[:, 1]` (column) | Yes | start=1 element, stride=16 bytes (single stride works) |
| `a[:, ::2]` (stepped) | Yes | stride change |
| Fancy indexing `a[[0,2]]` | No | scattered data, no single stride |
| Boolean indexing `a[a>5]` | No | scattered |
| `a.T.reshape(...)` | *Maybe* | copy if non-contiguous, view if contiguous |
| `flatten()` | No | always a copy |
| `ravel()` | *Maybe* | only if contiguous |
| `astype()` | No | new values |
| `+`, `+=` arithmetic | No | ufunc returns new array |
| `copy()` | No | explicit copy |
| `= a[a>5]` (fancy, lvalue) | No object | in-place `__setitem__` |

## The Consequences

### The Good
- **Free views**: transpose 1600 MB in nanoseconds (Aalto).
- **Memory efficiency**: one buffer, many views.
- **Zero-copy reshaping**: view the same data differently.

### The Bad
- **Alias entropy**: modifying `b` (a view of `a`) modifies `a` — silent mutation. Every source calls this out.
- **Memory leaks**: "If `b = a[:100]` is used instead, `a` is referenced by `b` and will persist in memory even if `del a` is executed" (NumPy docs, exact). "New views into arrays mean the object reference counts for the data buffer increase" (NumPy internals).
- **The `a.T.reshape` trap**: reshape after transpose copies — seconds, not nanoseconds (Aalto + SO 36995289).
- **Non-contiguous column strides**: a column slice `a[:, 1]` is a view, but columns can't be strided freely — only if the layout actually permits.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Top: b = a[:100] then del a. The name a is gone, but b.base still holds a&#x27;s array object, so the whole big buffer stays in memory. Bottom: b = a[:100].copy() then del a. b owns a small new buffer and the big buffer can be freed."><title>Top: b = a[:100] then del a. The name a is gone, but b.base still holds a's array object, so the whole big buffer stays in memory. Bottom: b = a[:100].copy() then del a. b owns a small new buffer and the big buffer can be freed.</title><desc>A small slice keeps the whole parent buffer alive through b.base; copying the slice lets the big buffer be freed after del a.</desc>
<defs><marker id="d052dm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d052dm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d052dm2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="22">b = a[:100]; del a</text>
<rect class="bxa" x="20" y="40" width="50" height="34" rx="5"/>
<text class="mono" x="45" y="61.9" text-anchor="middle">b</text>
<path class="lw" d="M70,57 H96" marker-end="url(#d052dm1)"/>
<text class="s m" x="83" y="36" text-anchor="middle">base</text>
<rect class="bxw" x="100" y="40" width="150" height="34" rx="5"/>
<text class="s" x="175" y="61.2" text-anchor="middle">a's array object</text>
<path class="lw" d="M250,57 H276" marker-end="url(#d052dm1)"/>
<rect class="bxw" x="280" y="40" width="180" height="34" rx="0"/>
<rect class="bxa" x="280" y="40" width="24" height="34" rx="0"/>
<text class="s wa" x="370" y="94" text-anchor="middle">big buffer stays alive</text>
<text class="s m" x="100" y="94">name a is gone</text>
<text class="h mono" x="20" y="140">b = a[:100].copy(); del a</text>
<rect class="bxo" x="20" y="158" width="50" height="34" rx="5"/>
<text class="mono" x="45" y="179.9" text-anchor="middle">b</text>
<path class="lo" d="M70,175 H96" marker-end="url(#d052dm2)"/>
<rect class="bxo" x="100" y="158" width="150" height="34" rx="5"/>
<text class="s" x="175" y="179.2" text-anchor="middle">new array</text>
<path class="lo" d="M250,175 H276" marker-end="url(#d052dm2)"/>
<rect class="bxo" x="280" y="158" width="24" height="34" rx="0"/>
<rect class="bx dash" x="316" y="158" width="144" height="34" rx="0"/>
<text class="s ok" x="388" y="180" text-anchor="middle">old buffer: freed</text>
<text class="s ok" x="292" y="212">100 items</text>
</svg>
<figcaption>A small slice keeps the whole parent buffer alive through b.base; copying the slice lets the big buffer be freed after del a.</figcaption>
</figure>

### The Ugly
- **`a += a.T`**: a non-symmetric result; the in-place operator writes into `a` while `a.T` reads it (SO 36787025 + numpy issue 6119).
- **`a = a + 100` vs `a += 100`**: the former rebinding the name to a new array; the latter writes into the shared buffer and changes every view.
- **Mixed advanced indexing**: `y.base is not None` on a copy — the `base` attribute is not the ultimate test; `np.shares_memory()` is (numpy core dev seberg).
- **`c = a[[0, 2]]`**: `c.base` is None — you copy without realizing it.

## Checklist: how to tell

1. `b.base is None` → b owns its data (quick check).
2. `b.base is a` → b is a view of a.
3. `np.shares_memory(a, b)` → exact boolean (the definitive check — but can be slow on huge arrays).
4. `b.flags.owndata` → True = owns its data.
5. `np.may_share_memory(a, b)` → fast, errs on the side of "maybe".

## What is still missing

- `np.shares_memory()` source semantics for overlapping memory ranges (address-level proof).
- The `UPDATEIFCOPY` flag (removed in NumPy 2.x).
- A code run reproducing the three stories: `a += a.T` asymmetry, `a.T.reshape` copy, memory leak with `del a`.
- Benchmark comparison of `ravel` vs `flatten` on non-contiguous data.

## Next targets

- 040: Reshaping and the Stride Connection (reshape mechanics + broadcasting memory)

---

<!-- Continue appending research findings as we go -->
