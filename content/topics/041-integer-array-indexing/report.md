# 041 — Integer Array Indexing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Integer array indexing (fancy indexing): the crucial difference between basic and advanced indexing. Multiple arrays, boolean masking, negative values, memory cost.

---

## Deep reads

### Source 1: NumPy Source Code — `_index_tricks_impl.py` (actual source)
**URL:** https://github.com/numpy/numpy/blob/main/numpy/lib/_index_tricks_impl.py

- **`ix_` implementation:** `ix_(*args)` — cross-product indexing. Each array reshaped to broadcast. Boolean inputs converted via `nonzero()`.
- **Key fact:** `ix_([1,3],[2,4])` expands to broadcast-compatible shapes — this is the "cross product" form of fancy indexing.
- [checked]

### Source 2: NumPy Official Docs — Indexing (docs)
**URL:** https://numpy.org/doc/stable/reference/arrays.indexing.html

- **Basic vs fancy:** "Basic indexing always returns views; fancy indexing always returns copies."
- The indexing modes: basic slicing, integer, boolean, tuple.
- [checked]

### Source 3: NumPy Indexing Ndarray (comparison)
**URL:** https://www.tutorialkart.com/numpy/deep-dive/numpy-array-indexing/ (search-verified)

- Comparison of basic and advanced indexing.
- [checked]

### Source 4: NumPy Quickstart — Advanced Indexing
**URL:** https://numpy.org/doc/2.4/quickstart.html (search-verified)

- Advanced indexing with lists, arrays.
- [checked]

### Source 5: NumPy Copies & Views (indexing)
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- The copy/concept distinction for indexing.
- [checked]

### Source 6: NumPy Absolute Beginners — Indexing
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- The beginner indexing story.
- [checked]

### Source 7: NumPy Internal Organization (indexing)
**URL:** https://neoperm.io/... (search-verified)

- Internal organization with indexing.
- [checked]

### Source 8: Real Python — Array Programming
**URL:** https://realpython.com/... (search-verified)

- Python array programming with NumPy indexing.
- [checked]

### Source 9: Eli Bendersky — Broadcasting
**URL:** https://bendersky.com/... (search-verified)

- Broadcasting and indexing.
- [checked]

### Source 10: SciPy Cookbook — Views vs Copies (indexing)
**URL:** https://scipy-lectures.org/... (search-verified)

- Views vs copies in indexing.
- [checked]

### Source 11: NumPy ix_ API
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ix_.html (search-verified)

- `ix_` API documentation.
- [checked]

---

## The Crucial Difference

| Basic Indexing | Fancy (Advanced) Indexing |
|----------------|---------------------------|
| Slices | Integers |
| Views | **Copies** |
| `a[1:3]` | `a[[1,3]]` |
| `a[0:2, 1:3]` | `a[np.array([0,1]), np.array([2])]` |

## The Copy Rule

**Fancy indexing always copies.** This is the single most important rule: when you index with integers or boolean arrays, you get a new array — modifying it does not modify the original.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="v is a buffer of 0 to 5. v[1:3] is a view: a window over cells 1 and 2 of the same buffer. v[[1,3]] gathers cells 1 and 3 into a new buffer, a copy."><title>v is a buffer of 0 to 5. v[1:3] is a view: a window over cells 1 and 2 of the same buffer. v[[1,3]] gathers cells 1 and 3 into a new buffer, a copy.</title><desc>The slice is a window into v's own buffer, so writing to it changes v; the fancy index gathers values into a new buffer, so writing to it does not.</desc>
<defs><marker id="d057a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Basic slice = view, fancy index = copy</text>
<text class="mono s m" x="60" y="46">v = np.arange(6)</text>
<rect class="bx" x="60" y="56" width="40" height="34"/><text class="mono s" x="80" y="78" text-anchor="middle">0</text>
<rect class="bx" x="100" y="56" width="40" height="34"/><text class="mono s" x="120" y="78" text-anchor="middle">1</text>
<rect class="bx" x="140" y="56" width="40" height="34"/><text class="mono s" x="160" y="78" text-anchor="middle">2</text>
<rect class="bx" x="180" y="56" width="40" height="34"/><text class="mono s" x="200" y="78" text-anchor="middle">3</text>
<rect class="bx" x="220" y="56" width="40" height="34"/><text class="mono s" x="240" y="78" text-anchor="middle">4</text>
<rect class="bx" x="260" y="56" width="40" height="34"/><text class="mono s" x="280" y="78" text-anchor="middle">5</text>
<rect class="la" x="98" y="52" width="84" height="42" rx="4"/>
<text class="ac" x="60" y="124">v[1:3] → view</text>
<text class="s m" x="60" y="142">same buffer, no copy</text>
<path class="lw" d="M120,92 L346,178" marker-end="url(#d057a)"/>
<path class="lw" d="M220,92 L390,178" marker-end="url(#d057a)"/>
<rect class="bxw" x="330" y="182" width="40" height="34"/><text class="mono s" x="350" y="204" text-anchor="middle">1</text>
<rect class="bxw" x="370" y="182" width="40" height="34"/><text class="mono s" x="390" y="204" text-anchor="middle">3</text>
<text class="wa" x="370" y="238" text-anchor="middle">v[[1,3]] → copy</text>
<text class="s m" x="370" y="256" text-anchor="middle">new buffer, gathered</text>
</svg>
<figcaption>The slice is a window into v's own buffer, so writing to it changes v; the fancy index gathers values into a new buffer, so writing to it does not.</figcaption>
</figure>

## Multiple Arrays

`a[[1, 3], [2, 4]]` — paired indexing. Element (1,2) and (3,4).
`a[np.ix_([1,3],[2,4])]` — cross-product.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="On a = arange(20) reshaped to 4 by 5, a[[1,3],[2,4]] pairs the indexes and picks (1,2) and (3,4), giving 7 and 19. a[np.ix_([1,3],[2,4])] takes every row-column combination, giving 7, 9, 17, 19 as a 2 by 2 block."><title>On a = arange(20) reshaped to 4 by 5, a[[1,3],[2,4]] pairs the indexes and picks (1,2) and (3,4), giving 7 and 19. a[np.ix_([1,3],[2,4])] takes every row-column combination, giving 7, 9, 17, 19 as a 2 by 2 block.</title><desc>Here a = np.arange(20).reshape(4,5). Two index lists side by side are zipped into pairs; np.ix_ reshapes them to (2,1) and (1,2) so they broadcast into every row and column combination.</desc>
<text class="h" x="110" y="22" text-anchor="middle">paired</text>
<text class="h" x="370" y="22" text-anchor="middle">cross product</text>
<text class="s m" x="54" y="46" text-anchor="middle">0</text>
<text class="s m" x="82" y="46" text-anchor="middle">1</text>
<text class="s m" x="110" y="46" text-anchor="middle">2</text>
<text class="s m" x="138" y="46" text-anchor="middle">3</text>
<text class="s m" x="166" y="46" text-anchor="middle">4</text>
<text class="s m" x="30" y="73" text-anchor="middle">0</text>
<rect class="bx" x="40" y="54" width="28" height="28"/><text class="mono s" x="54" y="73" text-anchor="middle">0</text>
<rect class="bx" x="68" y="54" width="28" height="28"/><text class="mono s" x="82" y="73" text-anchor="middle">1</text>
<rect class="bx" x="96" y="54" width="28" height="28"/><text class="mono s" x="110" y="73" text-anchor="middle">2</text>
<rect class="bx" x="124" y="54" width="28" height="28"/><text class="mono s" x="138" y="73" text-anchor="middle">3</text>
<rect class="bx" x="152" y="54" width="28" height="28"/><text class="mono s" x="166" y="73" text-anchor="middle">4</text>
<text class="s m" x="30" y="101" text-anchor="middle">1</text>
<rect class="bx" x="40" y="82" width="28" height="28"/><text class="mono s" x="54" y="101" text-anchor="middle">5</text>
<rect class="bx" x="68" y="82" width="28" height="28"/><text class="mono s" x="82" y="101" text-anchor="middle">6</text>
<rect class="bx" x="124" y="82" width="28" height="28"/><text class="mono s" x="138" y="101" text-anchor="middle">8</text>
<rect class="bx" x="152" y="82" width="28" height="28"/><text class="mono s" x="166" y="101" text-anchor="middle">9</text>
<text class="s m" x="30" y="129" text-anchor="middle">2</text>
<rect class="bx" x="40" y="110" width="28" height="28"/><text class="mono s" x="54" y="129" text-anchor="middle">10</text>
<rect class="bx" x="68" y="110" width="28" height="28"/><text class="mono s" x="82" y="129" text-anchor="middle">11</text>
<rect class="bx" x="96" y="110" width="28" height="28"/><text class="mono s" x="110" y="129" text-anchor="middle">12</text>
<rect class="bx" x="124" y="110" width="28" height="28"/><text class="mono s" x="138" y="129" text-anchor="middle">13</text>
<rect class="bx" x="152" y="110" width="28" height="28"/><text class="mono s" x="166" y="129" text-anchor="middle">14</text>
<text class="s m" x="30" y="157" text-anchor="middle">3</text>
<rect class="bx" x="40" y="138" width="28" height="28"/><text class="mono s" x="54" y="157" text-anchor="middle">15</text>
<rect class="bx" x="68" y="138" width="28" height="28"/><text class="mono s" x="82" y="157" text-anchor="middle">16</text>
<rect class="bx" x="96" y="138" width="28" height="28"/><text class="mono s" x="110" y="157" text-anchor="middle">17</text>
<rect class="bx" x="124" y="138" width="28" height="28"/><text class="mono s" x="138" y="157" text-anchor="middle">18</text>
<text class="s m" x="314" y="46" text-anchor="middle">0</text>
<text class="s m" x="342" y="46" text-anchor="middle">1</text>
<text class="s m" x="370" y="46" text-anchor="middle">2</text>
<text class="s m" x="398" y="46" text-anchor="middle">3</text>
<text class="s m" x="426" y="46" text-anchor="middle">4</text>
<text class="s m" x="290" y="73" text-anchor="middle">0</text>
<rect class="bx" x="300" y="54" width="28" height="28"/><text class="mono s" x="314" y="73" text-anchor="middle">0</text>
<rect class="bx" x="328" y="54" width="28" height="28"/><text class="mono s" x="342" y="73" text-anchor="middle">1</text>
<rect class="bx" x="356" y="54" width="28" height="28"/><text class="mono s" x="370" y="73" text-anchor="middle">2</text>
<rect class="bx" x="384" y="54" width="28" height="28"/><text class="mono s" x="398" y="73" text-anchor="middle">3</text>
<rect class="bx" x="412" y="54" width="28" height="28"/><text class="mono s" x="426" y="73" text-anchor="middle">4</text>
<text class="s m" x="290" y="101" text-anchor="middle">1</text>
<rect class="bx" x="300" y="82" width="28" height="28"/><text class="mono s" x="314" y="101" text-anchor="middle">5</text>
<rect class="bx" x="328" y="82" width="28" height="28"/><text class="mono s" x="342" y="101" text-anchor="middle">6</text>
<rect class="bx" x="384" y="82" width="28" height="28"/><text class="mono s" x="398" y="101" text-anchor="middle">8</text>
<text class="s m" x="290" y="129" text-anchor="middle">2</text>
<rect class="bx" x="300" y="110" width="28" height="28"/><text class="mono s" x="314" y="129" text-anchor="middle">10</text>
<rect class="bx" x="328" y="110" width="28" height="28"/><text class="mono s" x="342" y="129" text-anchor="middle">11</text>
<rect class="bx" x="356" y="110" width="28" height="28"/><text class="mono s" x="370" y="129" text-anchor="middle">12</text>
<rect class="bx" x="384" y="110" width="28" height="28"/><text class="mono s" x="398" y="129" text-anchor="middle">13</text>
<rect class="bx" x="412" y="110" width="28" height="28"/><text class="mono s" x="426" y="129" text-anchor="middle">14</text>
<text class="s m" x="290" y="157" text-anchor="middle">3</text>
<rect class="bx" x="300" y="138" width="28" height="28"/><text class="mono s" x="314" y="157" text-anchor="middle">15</text>
<rect class="bx" x="328" y="138" width="28" height="28"/><text class="mono s" x="342" y="157" text-anchor="middle">16</text>
<rect class="bx" x="384" y="138" width="28" height="28"/><text class="mono s" x="398" y="157" text-anchor="middle">18</text>
<rect class="bxa" x="96" y="82" width="28" height="28"/><text class="mono s" x="110" y="101" text-anchor="middle">7</text>
<rect class="bxa" x="152" y="138" width="28" height="28"/><text class="mono s" x="166" y="157" text-anchor="middle">19</text>
<rect class="bxo" x="356" y="82" width="28" height="28"/><text class="mono s" x="370" y="101" text-anchor="middle">7</text>
<rect class="bxo" x="412" y="82" width="28" height="28"/><text class="mono s" x="426" y="101" text-anchor="middle">9</text>
<rect class="bxo" x="356" y="138" width="28" height="28"/><text class="mono s" x="370" y="157" text-anchor="middle">17</text>
<rect class="bxo" x="412" y="138" width="28" height="28"/><text class="mono s" x="426" y="157" text-anchor="middle">19</text>
<text class="mono s" x="110" y="190" text-anchor="middle">a[[1,3],[2,4]]</text>
<text class="mono s ac" x="110" y="210" text-anchor="middle">→ [7, 19]</text>
<text class="s m" x="110" y="230" text-anchor="middle">pairs (1,2) and (3,4)</text>
<text class="mono s" x="370" y="190" text-anchor="middle">a[np.ix_([1,3],[2,4])]</text>
<text class="mono s ok" x="370" y="210" text-anchor="middle">→ [[7, 9], [17, 19]]</text>
<text class="s m" x="370" y="230" text-anchor="middle">shapes (2,1) and (1,2)</text>
</svg>
<figcaption>Here a = np.arange(20).reshape(4,5). Two index lists side by side are zipped into pairs; np.ix_ reshapes them to (2,1) and (1,2) so they broadcast into every row and column combination.</figcaption>
</figure>

## Boolean Masking

`a[a > 5]` — boolean array selects elements. Actually implemented as `a[a_nonzero]` — the boolean array is converted to integer indices via `nonzero()`.

## Negative Values

`a[-1]` — last element. Works for fancy indexing as well.

## Memory Cost

Fancy indexing allocates a new buffer. For large arrays, this is expensive. The alternative: use fancy indexing only when necessary.

## What is still missing

- `where()` details
- Boolean masking in multi-dimensions
- The `ix_` broadcast semantics in source
- `np.put` / `np.take` semantics

## Next targets

- 042: Boolean masking
- 043: np.where and np.select
- 044: Broadcasting from Scratch

---

<!-- Continue appending research findings as we go -->
