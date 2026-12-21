# 42 — Boolean masking

**Part:** Python & Scientific Computing
**Status:** studying

## What we are looking at

Boolean masking (NumPy's "Boolean Array Indexing") is the practice of passing a boolean array of the same shape as a data array into `x[boolean_mask]`. The mask (a boolean array as selector) selects (or assigns to) only the elements where it is True. It is one of three forms of advanced indexing — the others are integer array indexing and basic slicing.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="x = [1., nan, 3., nan, 5.]. The mask ~np.isnan(x) is True, False, True, False, True. nonzero() turns it into indexes 0, 2, 4. x[mask] gathers 1., 3., 5. into a new buffer."><title>x = [1., nan, 3., nan, 5.]. The mask ~np.isnan(x) is True, False, True, False, True. nonzero() turns it into indexes 0, 2, 4. x[mask] gathers 1., 3., 5. into a new buffer.</title><desc>A boolean index works like x[mask.nonzero()]: the True positions become integer indexes, and the picked values are copied into a new, shorter array.</desc>
<defs><marker id="d058a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d058b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">x[mask]: mask → indexes → copy</text>
<text class="mono s" x="20" y="61">x</text>
<rect class="bx" x="150" y="40" width="56" height="32"/><text class="mono s" x="178" y="61" text-anchor="middle">1.</text>
<rect class="bxw" x="206" y="40" width="56" height="32"/><text class="mono s" x="234" y="61" text-anchor="middle">nan</text>
<rect class="bx" x="262" y="40" width="56" height="32"/><text class="mono s" x="290" y="61" text-anchor="middle">3.</text>
<rect class="bxw" x="318" y="40" width="56" height="32"/><text class="mono s" x="346" y="61" text-anchor="middle">nan</text>
<rect class="bx" x="374" y="40" width="56" height="32"/><text class="mono s" x="402" y="61" text-anchor="middle">5.</text>
<text class="mono s" x="20" y="125">~np.isnan(x)</text>
<rect class="bxa" x="150" y="104" width="56" height="32"/><text class="mono s" x="178" y="125" text-anchor="middle">True</text>
<path class="ln" d="M178,72 V102" marker-end="url(#d058a)"/>
<rect class="bx" x="206" y="104" width="56" height="32"/><text class="mono s m" x="234" y="125" text-anchor="middle">False</text>
<path class="ln" d="M234,72 V102" marker-end="url(#d058a)"/>
<rect class="bxa" x="262" y="104" width="56" height="32"/><text class="mono s" x="290" y="125" text-anchor="middle">True</text>
<path class="ln" d="M290,72 V102" marker-end="url(#d058a)"/>
<rect class="bx" x="318" y="104" width="56" height="32"/><text class="mono s m" x="346" y="125" text-anchor="middle">False</text>
<path class="ln" d="M346,72 V102" marker-end="url(#d058a)"/>
<rect class="bxa" x="374" y="104" width="56" height="32"/><text class="mono s" x="402" y="125" text-anchor="middle">True</text>
<path class="ln" d="M402,72 V102" marker-end="url(#d058a)"/>
<text class="mono s" x="20" y="189">.nonzero()</text>
<rect class="bxa" x="150" y="168" width="56" height="32"/><text class="mono s" x="178" y="189" text-anchor="middle">0</text>
<path class="la" d="M178,136 V166" marker-end="url(#d058b)"/>
<rect class="bxa" x="262" y="168" width="56" height="32"/><text class="mono s" x="290" y="189" text-anchor="middle">2</text>
<path class="la" d="M290,136 V166" marker-end="url(#d058b)"/>
<rect class="bxa" x="374" y="168" width="56" height="32"/><text class="mono s" x="402" y="189" text-anchor="middle">4</text>
<path class="la" d="M402,136 V166" marker-end="url(#d058b)"/>
<text class="mono s" x="20" y="261">x[mask]</text>
<rect class="bxo" x="150" y="240" width="56" height="32"/><text class="mono s" x="178" y="261" text-anchor="middle">1.</text>
<path class="la" d="M178,200 L178,238" marker-end="url(#d058b)"/>
<rect class="bxo" x="206" y="240" width="56" height="32"/><text class="mono s" x="234" y="261" text-anchor="middle">3.</text>
<path class="la" d="M290,200 L234,238" marker-end="url(#d058b)"/>
<rect class="bxo" x="262" y="240" width="56" height="32"/><text class="mono s" x="290" y="261" text-anchor="middle">5.</text>
<path class="la" d="M402,200 L290,238" marker-end="url(#d058b)"/>
<text class="s ok" x="330" y="252">new buffer:</text>
<text class="s ok" x="330" y="270">a copy, not a view</text>
</svg>
<figcaption>A boolean index works like x[mask.nonzero()]: the True positions become integer indexes, and the picked values are copied into a new, shorter array.</figcaption>
</figure>

## Research log

### Sources collected (14 notes)

| # | File | Source | Key claim |
|---|------|--------|-----------|
| 1 | [01-numpy-official-docs-indexing.md](notes/01-numpy-official-docs-indexing.md) | https://numpy.org/doc/stable/user/basics.indexing.html | Single boolean array ≡ `x[obj.nonzero()]`. Copy, not view. NaN filter example documented. |
| 2 | [02-scipy-cookbook-indexing.md](notes/02-scipy-cookbook-indexing.md) | https://scipy.github.io/old-wiki/pages/Cookbook/Indexing | Multi-boolean mask == diagonal pairing via `nonzero()`; `ix_()` fixes it. |
| 3 | [03-so-boolean-vs-where.md](notes/03-so-boolean-vs-where.md) | https://stackoverflow.com/questions/67468493 | `arr[mask]` 534 ns vs `arr[np.where(mask)]` 2.18 µs. `np.where(cond)` = `cond.nonzero()`. |
| 4 | [04-so-weird-2d-boolean.md](notes/04-so-weird-2d-boolean.md) | https://stackoverflow.com/questions/7820809 | `a[m1,m2] == a[m1.nonzero(), m2.nonzero()]` — diagonal only. `ix_` = cross product. |
| 5 | [05-medium-high-performance-booleans.md](notes/05-medium-high-performance-booleans.md) | https://medium.com/swlh/high-performance-boolean-indexing-in-numpy-and-pandas-7fb5d84e28ed | "create a mask of True/False values, apply this mask directly". Row/column selection example. |
| 6 | [06-numpy-ma-masking-tutorial.md](notes/06-numpy-ma-masking-tutorial.md) | https://numpy.org/doc/stable/reference/maskedarray.generic.html | Masked array = ndarray + boolean mask + fill_value. `~mask` as index. `masked_invalid` for NaN. |
| 7 | [07-pandas-indexing-masking.md](notes/07-pandas-indexing-masking.md) | https://pandas.pydata.org/docs/user_guide/indexing.html | NA in boolean mask → False. `mask()` = inverse of `where()`. `df.filter(cond=...)`. |
| 8 | [08-itpathshaala-boolean-masks.md](notes/08-itpathshaala-boolean-masks.md) | https://www.itpathshaala.com/tutorials/numpy/boolean-masks-and-indexing.html | 6-step beginner tutorial. `&` not `and`. |
| 9 | [09-so-masked-array-dtype.md](notes/09-so-masked-array-dtype.md) | https://stackoverflow.com/questions/38454972 | dtype rule: int mask → length of mask (selection); bool mask → count of True (filter). Masked arrays use `.compressed()`. |
| 10 | [10-numpy-issue-30720-empty-mask.md](notes/10-numpy-issue-30720-empty-mask.md) | https://github.com/numpy/numpy/issues/30720 | `a[[False],[True,True]]` → shape mismatch (0,) vs (2,). jakevdp: boolean indices can't broadcast directly like integer ones. |
| 11 | [11-reintech-optimizing.md](notes/11-reintech-optimizing.md) | https://reintech.io/blog/optimizing-boolean-masked-array-operations-numpy | 10–100× speedup over loops. `&`/`|`/`~` not `and`/`or`. masked arrays beat NaN. |
| 12 | [12-plus2net-vectorization.md](notes/12-plus2net-vectorization.md) | https://www.plus2net.com/python/numpy-vectorization-patterns.php | `out_vec = np.where(x % 2 == 1, 0, x)` vs `out_loop`. timeit side-by-side. |
| 13 | [13-scikit-learn-preprocessing.md](notes/13-scikit-learn-preprocessing.md) | https://scikit-learn.org/0.19/modules/preprocessing.html | Binarization = threshold → boolean values. Imputation replaces NaNs. |
| 14 | [14-medium-day-36-numpy-masks.md](notes/14-medium-day-36-numpy-masks.md) | https://medium.com/@ratnesh3345/day-36-numpy-day-2-indexing-slicing-boolean-masks-8a404837ce5c | "A boolean mask is just an array of True/False values the same shape as your data" (Day 36 series). |

### Key findings

1. **Core mechanics:** A boolean array index is equivalent to `x[b.nonzero()]` where `nonzero()` returns a tuple of integer index arrays, one per dimension. Advanced indexing always returns a **copy**, never a view (docs).
2. **Efficiency:** `arr[mask]` is 4× faster than `arr[np.where(mask)]` on small arrays (534 ns vs 2.18 µs) because `np.where(cond)` detours through `nonzero()` (SO by hpaulj, NumPy maintainer).
3. **The mask-vs-dtype trap:** An integer array of 0/1 used as an index is a **selection/lookup** (`data[mask2]` → length = len(mask)); a boolean array is a **filter** (`data[mask1]` → length = count of True). Coerce with `.astype(bool)`.
4. **Multi-dimension gotcha:** Multiple boolean masks broadcast against each other's `nonzero()` counts — diagonal pairing only. `np.ix_()` is required for cross-product selection.
5. **NaN & missing data:** `np.isnan(x)` + `~mask` filters NaNs; `numpy.ma` (masked arrays) keeps the original data with a boolean `mask` + `fill_value` instead of NaN pollution. pandas propagates NA in a boolean mask as False.
6. **ML context:** scikit-learn's `Binarizer` thresholdes features to boolean values for Bernoulli models; preprocessing pipelines use boolean masks to dropout or impute missing values.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="data = [10, 20, 30, 40]. A bool mask True, False, True, False filters and gives [10, 30], length 2, the count of True. An int array 1, 0, 1, 0 looks up positions and gives [20, 10, 20, 10], length 4, the length of the mask."><title>data = [10, 20, 30, 40]. A bool mask True, False, True, False filters and gives [10, 30], length 2, the count of True. An int array 1, 0, 1, 0 looks up positions and gives [20, 10, 20, 10], length 4, the length of the mask.</title><desc>A bool mask keeps the True positions; an int array of 0s and 1s is read as positions to look up, so it returns data[1], data[0], data[1], data[0].</desc>
<defs><marker id="d058c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d058d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same 0/1 pattern, two meanings</text>
<text class="mono s" x="20" y="67">data</text>
<text class="s m" x="174" y="40" text-anchor="middle">0</text>
<rect class="bx" x="150" y="46" width="48" height="32"/><text class="mono s" x="174" y="67" text-anchor="middle">10</text>
<text class="s m" x="222" y="40" text-anchor="middle">1</text>
<rect class="bx" x="198" y="46" width="48" height="32"/><text class="mono s" x="222" y="67" text-anchor="middle">20</text>
<text class="s m" x="270" y="40" text-anchor="middle">2</text>
<rect class="bx" x="246" y="46" width="48" height="32"/><text class="mono s" x="270" y="67" text-anchor="middle">30</text>
<text class="s m" x="318" y="40" text-anchor="middle">3</text>
<rect class="bx" x="294" y="46" width="48" height="32"/><text class="mono s" x="318" y="67" text-anchor="middle">40</text>
<text class="mono s" x="20" y="119">bool mask</text>
<rect class="bxa" x="150" y="98" width="48" height="32"/><text class="mono s" x="174" y="119" text-anchor="middle">True</text>
<rect class="bx" x="198" y="98" width="48" height="32"/><text class="mono s m" x="222" y="119" text-anchor="middle">False</text>
<rect class="bxa" x="246" y="98" width="48" height="32"/><text class="mono s" x="270" y="119" text-anchor="middle">True</text>
<rect class="bx" x="294" y="98" width="48" height="32"/><text class="mono s m" x="318" y="119" text-anchor="middle">False</text>
<text class="s m" x="356" y="119">keep where True</text>
<text class="mono s" x="20" y="181">data[mask1]</text>
<rect class="bxo" x="150" y="160" width="48" height="32"/><text class="mono s" x="174" y="181" text-anchor="middle">10</text>
<path class="la" d="M174,130 L174,158" marker-end="url(#d058c)"/>
<rect class="bxo" x="198" y="160" width="48" height="32"/><text class="mono s" x="222" y="181" text-anchor="middle">30</text>
<path class="la" d="M270,130 L222,158" marker-end="url(#d058c)"/>
<text class="s ok" x="356" y="172">length 2 =</text>
<text class="s ok" x="356" y="190">count of True</text>
<path class="gr dash" d="M20,212 H460"/>
<text class="mono s" x="20" y="249">int 0/1</text>
<rect class="bx" x="150" y="228" width="48" height="32"/><text class="mono s" x="174" y="249" text-anchor="middle">1</text>
<rect class="bx" x="198" y="228" width="48" height="32"/><text class="mono s" x="222" y="249" text-anchor="middle">0</text>
<rect class="bx" x="246" y="228" width="48" height="32"/><text class="mono s" x="270" y="249" text-anchor="middle">1</text>
<rect class="bx" x="294" y="228" width="48" height="32"/><text class="mono s" x="318" y="249" text-anchor="middle">0</text>
<text class="s m" x="356" y="249">1 → data[1] = 20</text>
<text class="mono s" x="20" y="311">data[mask2]</text>
<rect class="bxw" x="150" y="290" width="48" height="32"/><text class="mono s" x="174" y="311" text-anchor="middle">20</text>
<path class="lw" d="M174,260 V288" marker-end="url(#d058d)"/>
<rect class="bxw" x="198" y="290" width="48" height="32"/><text class="mono s" x="222" y="311" text-anchor="middle">10</text>
<path class="lw" d="M222,260 V288" marker-end="url(#d058d)"/>
<rect class="bxw" x="246" y="290" width="48" height="32"/><text class="mono s" x="270" y="311" text-anchor="middle">20</text>
<path class="lw" d="M270,260 V288" marker-end="url(#d058d)"/>
<rect class="bxw" x="294" y="290" width="48" height="32"/><text class="mono s" x="318" y="311" text-anchor="middle">10</text>
<path class="lw" d="M318,260 V288" marker-end="url(#d058d)"/>
<text class="s wa" x="356" y="302">length 4 =</text>
<text class="s wa" x="356" y="320">len(mask)</text>
</svg>
<figcaption>A bool mask keeps the True positions; an int array of 0s and 1s is read as positions to look up, so it returns data[1], data[0], data[1], data[0].</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="b = arange(9) reshaped 3 by 3, m1 = m2 = True, False, True. b[m1, m2] pairs the nonzero indexes and picks only (0,0) and (2,2), giving [0, 8]. b[np.ix_(m1, m2)] picks every row and column combination, giving [[0, 2], [6, 8]]."><title>b = arange(9) reshaped 3 by 3, m1 = m2 = True, False, True. b[m1, m2] pairs the nonzero indexes and picks only (0,0) and (2,2), giving [0, 8]. b[np.ix_(m1, m2)] picks every row and column combination, giving [[0, 2], [6, 8]].</title><desc>Two masks given together are turned into index lists and zipped, so only the diagonal pairs come out; np.ix_ gives the full row-by-column block.</desc>
<text class="mono s" x="20" y="22">b = np.arange(9).reshape(3,3)</text>
<text class="mono s" x="20" y="40">m1 = m2 = [True, False, True]</text>
<text class="mono s" x="20" y="58">nonzero() → [0, 2] for both</text>
<text class="mono s" x="108" y="86" text-anchor="middle">b[m1, m2]</text>
<text class="mono s" x="348" y="86" text-anchor="middle">b[np.ix_(m1, m2)]</text>
<text class="s m" x="76" y="102" text-anchor="middle">T</text>
<text class="s m" x="108" y="102" text-anchor="middle">F</text>
<text class="s m" x="140" y="102" text-anchor="middle">T</text>
<text class="s m" x="50" y="129" text-anchor="middle">T</text>
<text class="s m" x="50" y="161" text-anchor="middle">F</text>
<text class="s m" x="50" y="193" text-anchor="middle">T</text>
<rect class="bx" x="92" y="108" width="32" height="32"/><text class="mono s" x="108" y="129" text-anchor="middle">1</text>
<rect class="bx" x="124" y="108" width="32" height="32"/><text class="mono s" x="140" y="129" text-anchor="middle">2</text>
<rect class="bx" x="60" y="140" width="32" height="32"/><text class="mono s" x="76" y="161" text-anchor="middle">3</text>
<rect class="bx" x="92" y="140" width="32" height="32"/><text class="mono s" x="108" y="161" text-anchor="middle">4</text>
<rect class="bx" x="124" y="140" width="32" height="32"/><text class="mono s" x="140" y="161" text-anchor="middle">5</text>
<rect class="bx" x="60" y="172" width="32" height="32"/><text class="mono s" x="76" y="193" text-anchor="middle">6</text>
<rect class="bx" x="92" y="172" width="32" height="32"/><text class="mono s" x="108" y="193" text-anchor="middle">7</text>
<rect class="bxw" x="60" y="108" width="32" height="32"/><text class="mono s" x="76" y="129" text-anchor="middle">0</text>
<rect class="bxw" x="124" y="172" width="32" height="32"/><text class="mono s" x="140" y="193" text-anchor="middle">8</text>
<text class="s m" x="316" y="102" text-anchor="middle">T</text>
<text class="s m" x="348" y="102" text-anchor="middle">F</text>
<text class="s m" x="380" y="102" text-anchor="middle">T</text>
<text class="s m" x="290" y="129" text-anchor="middle">T</text>
<text class="s m" x="290" y="161" text-anchor="middle">F</text>
<text class="s m" x="290" y="193" text-anchor="middle">T</text>
<rect class="bx" x="332" y="108" width="32" height="32"/><text class="mono s" x="348" y="129" text-anchor="middle">1</text>
<rect class="bx" x="300" y="140" width="32" height="32"/><text class="mono s" x="316" y="161" text-anchor="middle">3</text>
<rect class="bx" x="332" y="140" width="32" height="32"/><text class="mono s" x="348" y="161" text-anchor="middle">4</text>
<rect class="bx" x="364" y="140" width="32" height="32"/><text class="mono s" x="380" y="161" text-anchor="middle">5</text>
<rect class="bx" x="332" y="172" width="32" height="32"/><text class="mono s" x="348" y="193" text-anchor="middle">7</text>
<rect class="bxo" x="300" y="108" width="32" height="32"/><text class="mono s" x="316" y="129" text-anchor="middle">0</text>
<rect class="bxo" x="364" y="108" width="32" height="32"/><text class="mono s" x="380" y="129" text-anchor="middle">2</text>
<rect class="bxo" x="300" y="172" width="32" height="32"/><text class="mono s" x="316" y="193" text-anchor="middle">6</text>
<rect class="bxo" x="364" y="172" width="32" height="32"/><text class="mono s" x="380" y="193" text-anchor="middle">8</text>
<text class="mono s wa" x="108" y="226" text-anchor="middle">→ [0, 8]</text>
<text class="s m" x="108" y="246" text-anchor="middle">pairs (0,0), (2,2)</text>
<text class="mono s ok" x="348" y="226" text-anchor="middle">→ [[0, 2], [6, 8]]</text>
<text class="s m" x="348" y="246" text-anchor="middle">every row × column</text>
</svg>
<figcaption>Two masks given together are turned into index lists and zipped, so only the diagonal pairs come out; np.ix_ gives the full row-by-column block.</figcaption>
</figure>

### Subtopic coverage (12 asks)

| # | Subtopic | Sources |
|---|----------|---------|
| 1 | Boolean masking — core concept | 01, 05, 08, 14 |
| 2 | Boolean indexing vs boolean mask | 01, 09 |
| 3 | Boolean array as a selector | 01, 05, 07, 08 |
| 4 | Internal representation | 01, 02, 06 |
| 5 | ML/data-science examples | 05, 07, 13 |
| 6 | Boolean masks vs np.where | 03, 07, 12 |
| 7 | Broadcasting + boolean masks | 01, 02, 04, 12 |
| 8 | Boolean masking + fancy indexing | 01, 02, 04, 10 |
| 9 | Boolean mask vs direct indexing | 09, 01, 10 |
| 10 | Efficiency examples | 03, 11, 12 |
| 11 | Interview threads | 04, 03, 14 |
| 12 | Edge cases — NaN, rounding | 06, 07, 13, 10 |

## What to verify next

- Run the examples above (534 ns / 2.18 µs citation) locally with timeit to confirm on this box.
- Check `tree.json` — this topic has no entry yet; the learner will add it after the report is complete.
