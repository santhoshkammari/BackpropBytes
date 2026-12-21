# 145 — DataFrame structure and BlockManager layout

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Inside what looks like a dict of columns, the DataFrame's memory layout is instead a combination of an index and data stored in blocks managed by the BlockManager. The BlockManager keeps columns of the exact same dtype in a single continuous memory region. Columns blocked by their data type means columns that wouldn't be neighbours by their actual position still land in the same block, so a block also needs to store the position of its columns in the DataFrame (`df._data` BlockManager repr with IntBlock/FloatBlock slices). The DataFrame example: two int64 columns share one ndarray (`df['int64_1'].values.base` is the same `array([[1, 2, 3], [10, 20, 30]])` for `int64_1` and `int64_2`), one int32 block, one float64 block, and the `_data` output shows `IntBlock: slice(0, 2, 1), 2 x 3, dtype: int64` and `FloatBlock: slice(3, 4, 1), 1 x 3, dtype: float64`. Block consolidation — gluing blocks of the same dtype into one 2D ndarray — is not triggered immediately on assignment, it is delayed until an operation that benefits from it. When it is triggered, a new block of the size of n + 1 is created and the data from the existing columns and the data from the new column is copied in. Consolidation is triggered by specific methods (`diff`, `take`, `xs`, `reindex`, `values`, `fillna`, `replace`, `resample`, `groupby`, `concat`, `_setitem_with_indexer`), or when the BlockManager has more than 100 blocks. The BlockManager exists because row-oriented operations on a columnar structure required NumPy 2D arrays; Wes McKinney introduced it in July 2011. The four documented drawbacks are code complexity, loss of user visibility into memory use (memory-doubling from a naive dict of ndarrays), unavoidable consolidation (e.g. read_csv), and microperformance/indexing slowness (a many-layered onion where operations weave through dozens of functions).

## Deep reads

### Source 1: https://uwekorn.com/2020/05/24/the-one-pandas-internal.html — Uwe Korn: the BlockManager
**URL:** https://uwekorn.com/2020/05/24/the-one-pandas-internal.html
- "**The BlockManager keeps columns of the exact same dtype in a single continuous memory region.**"
- "The actual memory layout of a DataFrame is a bit different though (see the figure below). This is due to the fact that the data structure is not simply a dict of arrays. Instead a `pandas.DataFrame` is a combination of an index (omitted in the image) and the data stored in blocks as managed by the `BlockManager`."
- "An important detail is also that columns are blocked by their data type. Columns that wouldn't be neighbours by their actual position still land in the same block. This means a block also needs to store the position of its columns in the DataFrame."
- "df._data: BlockManager. Items: Index(['int64_1', 'int64_2', 'int32_1', 'float64_1'], dtype='object'). Axis 1: RangeIndex(start=0, stop=3, step=1). FloatBlock: slice(3, 4, 1), 1 x 3, dtype: float64. IntBlock: slice(0, 2, 1), 2 x 3, dtype: int64. IntBlock: slice(2, 3, 1), 1 x 3, dtype: int32."

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Four DataFrame columns at positions 0 to 3. The two int64 columns go into one IntBlock with slice(0, 2, 1) and shape 2 x 3; int32_1 goes to an IntBlock with slice(2, 3, 1); float64_1 goes to a FloatBlock with slice(3, 4, 1)."><title>Four DataFrame columns at positions 0 to 3. The two int64 columns go into one IntBlock with slice(0, 2, 1) and shape 2 x 3; int32_1 goes to an IntBlock with slice(2, 3, 1); float64_1 goes to a FloatBlock with slice(3, 4, 1).</title><desc>The BlockManager stores one block per dtype; each slice records which column positions the block holds.</desc>
<defs><marker id="d144aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d144an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">df._data: one block per dtype</text>
<text class="s m" x="67" y="46" text-anchor="middle">position 0</text>
<rect class="bxa" x="10" y="54" width="114" height="24" rx="4"/>
<text class="s ac" x="67" y="70.32" text-anchor="middle">int64_1</text>
<rect class="bx" x="10" y="78" width="114" height="20"/>
<rect class="bx" x="10" y="98" width="114" height="20"/>
<rect class="bx" x="10" y="118" width="114" height="20"/>
<text class="s m" x="189" y="46" text-anchor="middle">position 1</text>
<rect class="bxa" x="132" y="54" width="114" height="24" rx="4"/>
<text class="s ac" x="189" y="70.32" text-anchor="middle">int64_2</text>
<rect class="bx" x="132" y="78" width="114" height="20"/>
<rect class="bx" x="132" y="98" width="114" height="20"/>
<rect class="bx" x="132" y="118" width="114" height="20"/>
<text class="s m" x="311" y="46" text-anchor="middle">position 2</text>
<rect class="bxa" x="254" y="54" width="114" height="24" rx="4"/>
<text class="s ac" x="311" y="70.32" text-anchor="middle">int32_1</text>
<rect class="bx" x="254" y="78" width="114" height="20"/>
<rect class="bx" x="254" y="98" width="114" height="20"/>
<rect class="bx" x="254" y="118" width="114" height="20"/>
<text class="s m" x="433" y="46" text-anchor="middle">position 3</text>
<rect class="bxa" x="376" y="54" width="114" height="24" rx="4"/>
<text class="s ac" x="433" y="70.32" text-anchor="middle">float64_1</text>
<rect class="bx" x="376" y="78" width="114" height="20"/>
<rect class="bx" x="376" y="98" width="114" height="20"/>
<rect class="bx" x="376" y="118" width="114" height="20"/>
<text class="s m" x="250" y="158" text-anchor="middle">3 rows</text>
<rect class="bxa" x="10" y="196" width="236" height="70" rx="4"/>
<text x="128" y="219" text-anchor="middle">IntBlock</text>
<text class="s mono" x="128" y="236" text-anchor="middle">slice(0, 2, 1)</text>
<text class="s m" x="128" y="253" text-anchor="middle">2 x 3, int64</text>
<rect class="bx" x="254" y="196" width="114" height="70" rx="4"/>
<text x="311" y="219" text-anchor="middle">IntBlock</text>
<text class="s mono" x="311" y="236" text-anchor="middle">slice(2, 3, 1)</text>
<text class="s m" x="311" y="253" text-anchor="middle">1 x 3, int32</text>
<rect class="bx" x="376" y="196" width="114" height="70" rx="4"/>
<text x="433" y="219" text-anchor="middle">FloatBlock</text>
<text class="s mono" x="433" y="236" text-anchor="middle">slice(3, 4, 1)</text>
<text class="s m" x="433" y="253" text-anchor="middle">1 x 3, float64</text>
<path class="la" d="M67,140 L90,194" marker-end="url(#d144aa)"/>
<path class="la" d="M189,140 L166,194" marker-end="url(#d144aa)"/>
<path class="ln" d="M311,140 L311,194" marker-end="url(#d144an)"/>
<path class="ln" d="M433,140 L433,194" marker-end="url(#d144an)"/>
<text class="s m" x="250" y="290" text-anchor="middle">same dtype → same block</text>
</svg>
<figcaption>The BlockManager stores one block per dtype; each slice records which column positions the block holds.</figcaption>
</figure>

- "To find how the DataFrame is stored in memory, we can look at its internal storage object `df._data`... As expected, the DataFrame contains three blocks, one for each dtype."
- "df = pd.DataFrame({'int64_1': ..., 'int64_2': ..., 'int32_1': ..., 'float64_1': ...}). To find how the DataFrame is stored in memory, we look at `df['int64_1'].values.base` — the same base for both int64 columns."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The int64 block is a 2 by 3 array: row 0 holds int64_1 values 1, 2, 3 and row 1 holds int64_2 values 10, 20, 30. In memory the six numbers sit side by side, and both columns are views whose base is this one array."><title>The int64 block is a 2 by 3 array: row 0 holds int64_1 values 1, 2, 3 and row 1 holds int64_2 values 10, 20, 30. In memory the six numbers sit side by side, and both columns are views whose base is this one array.</title><desc>Each column of the block is one row of the 2 x 3 array, so both columns are views into one memory region.</desc>
<defs><marker id="d144bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two int64 columns, one ndarray</text>
<text class="s m" x="218" y="52" text-anchor="middle">row 0</text>
<text class="s m" x="274" y="52" text-anchor="middle">row 1</text>
<text class="s m" x="330" y="52" text-anchor="middle">row 2</text>
<rect class="bxa" x="190" y="60" width="56" height="32"/>
<text class="mono" x="218" y="81.04" text-anchor="middle">1</text>
<rect class="bxa" x="246" y="60" width="56" height="32"/>
<text class="mono" x="274" y="81.04" text-anchor="middle">2</text>
<rect class="bxa" x="302" y="60" width="56" height="32"/>
<text class="mono" x="330" y="81.04" text-anchor="middle">3</text>
<rect class="bxa" x="190" y="92" width="56" height="32"/>
<text class="mono" x="218" y="113.04" text-anchor="middle">10</text>
<rect class="bxa" x="246" y="92" width="56" height="32"/>
<text class="mono" x="274" y="113.04" text-anchor="middle">20</text>
<rect class="bxa" x="302" y="92" width="56" height="32"/>
<text class="mono" x="330" y="113.04" text-anchor="middle">30</text>
<text class="mono s" x="180" y="81" text-anchor="end">int64_1</text>
<text class="mono s" x="180" y="113" text-anchor="end">int64_2</text>
<text class="s" x="368" y="81">shape 2 x 3</text>
<text class="s m" x="368" y="113">(cols, rows)</text>
<path class="ln" d="M240,130 V160" marker-end="url(#d144bn)"/>
<text class="s m" x="250" y="150">in memory</text>
<rect class="bxo" x="90" y="166" width="50" height="30"/>
<text class="mono" x="115" y="186.04" text-anchor="middle">1</text>
<rect class="bxo" x="140" y="166" width="50" height="30"/>
<text class="mono" x="165" y="186.04" text-anchor="middle">2</text>
<rect class="bxo" x="190" y="166" width="50" height="30"/>
<text class="mono" x="215" y="186.04" text-anchor="middle">3</text>
<rect class="bxa" x="240" y="166" width="50" height="30"/>
<text class="mono" x="265" y="186.04" text-anchor="middle">10</text>
<rect class="bxa" x="290" y="166" width="50" height="30"/>
<text class="mono" x="315" y="186.04" text-anchor="middle">20</text>
<rect class="bxa" x="340" y="166" width="50" height="30"/>
<text class="mono" x="365" y="186.04" text-anchor="middle">30</text>
<path class="ln" d="M92,204 V210 H238 V204"/>
<path class="ln" d="M242,204 V210 H388 V204"/>
<text class="s mono" x="165" y="228" text-anchor="middle">df['int64_1']</text>
<text class="s mono" x="165" y="244" text-anchor="middle">.values</text>
<text class="s mono" x="315" y="228" text-anchor="middle">df['int64_2']</text>
<text class="s mono" x="315" y="244" text-anchor="middle">.values</text>
<text class="s ok" x="240" y="282" text-anchor="middle">.base is the same array for both</text>
</svg>
<figcaption>Each column of the block is one row of the 2 x 3 array, so both columns are views into one memory region.</figcaption>
</figure>

- "Block consolidation is not triggered immediately on assignment. Instead, it is delayed until an operation that benefits from it. This has the advantage that adding column-by-column to your DataFrame doesn't result in an enormous amount of copying."
- "If you add a column of the same type though and consolidation is triggered, a new block of the size of `n + 1` is created. Afterwards, the data from the existing columns and the data from the new column is copied in."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Start with an int64 block of 2 columns. Adding an int64 column makes a separate one-column block with no copy. Later an operation such as groupby consolidates: a new block of 3 columns is made and the old data is copied in."><title>Start with an int64 block of 2 columns. Adding an int64 column makes a separate one-column block with no copy. Later an operation such as groupby consolidates: a new block of 3 columns is made and the old data is copied in.</title><desc>Adding a column is cheap; the copy into one n + 1 block happens later, when an operation needs it.</desc>
<defs><marker id="d144cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d144cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Consolidation is delayed</text>
<rect class="bxa" x="170" y="40" width="140" height="16"/>
<rect class="bxa" x="170" y="56" width="140" height="16"/>
<text class="s m" x="240" y="88" text-anchor="middle">IntBlock, n = 2</text>
<path class="ln" d="M240,96 V122" marker-end="url(#d144cn)"/>
<text class="s" x="250" y="114">add an int64 column: no copy</text>
<rect class="bxa" x="90" y="130" width="140" height="16"/>
<rect class="bxa" x="90" y="146" width="140" height="16"/>
<text class="s m" x="160" y="178" text-anchor="middle">IntBlock, n = 2</text>
<rect class="bxo" x="280" y="130" width="140" height="16"/>
<text class="s m" x="350" y="162" text-anchor="middle">new IntBlock, n = 1</text>
<path class="ln" d="M240,184 V222" marker-end="url(#d144cn)"/>
<text class="s" x="250" y="202">groupby, reindex, concat ...</text>
<text class="s" x="250" y="218">trigger consolidation</text>
<rect class="bxw" x="170" y="232" width="140" height="16"/>
<rect class="bxw" x="170" y="248" width="140" height="16"/>
<rect class="bxw" x="170" y="264" width="140" height="16"/>
<text class="s m" x="240" y="296" text-anchor="middle">new IntBlock, n + 1 = 3</text>
<path class="lw dash" d="M90,146 H66 V266 H166" marker-end="url(#d144cw)"/>
<path class="lw dash" d="M420,138 H444 V266 H314" marker-end="url(#d144cw)"/>
<text class="s wa" x="74" y="256">copy</text>
<text class="s wa" x="436" y="256" text-anchor="end">copy</text>
<text class="s wa" x="240" y="318" text-anchor="middle">old blocks copied into the new one</text>
</svg>
<figcaption>Adding a column is cheap; the copy into one n + 1 block happens later, when an operation needs it.</figcaption>
</figure>

- "Block consolidation is only triggered on operations that benefit from it... The BlockManager is an internal implementation detail, it is not visible from the outside which operations trigger the consolidation... `diff`, `take`, `xs`, `reindex`, `_is_mixed_type`, `_is_numeric_mixed_type`, `values`, `fillna`, `replace`, `resample`, `_setitem_with_indexer`, `groupby`, `pandas.concat`, and if the BlockManager has more than 100 blocks."
- "If one of these operations triggers a block consolidation though (`.loc` does always check whether it should do one), they can take nearly a second, making them much more expensive."

### Source 2: https://github.com/pydata/pandas-design/blob/master/source/internal-architecture.rst — Wes McKinney, internal architecture
**URL:** https://github.com/pydata/pandas-design/blob/master/source/internal-architecture.rst
- "Deep inside the belly pandas objects, there is a data structure called `BlockManager` which, at a high level, is responsible for managing the physical arrays where the data inside a Series or DataFrame is looked after."
- "The reason that `BlockManager` exists at all goes back to some ancient pandas history. Originally, the data in `pandas.DataFrame` was stored in a Python `dict` object... since the business logic of pandas's internals was originally implemented in pure Python, there was a marked performance difference between column-oriented operations and row-oriented operations."
- "When you would invoke an operation that benefited from a single *consolidated* 2-dimensional ndarray of say `float64` dtype (for example: using `reindex` or performing a row-oriented operation), the BlockManager would glue together its accumulated pieces to create a single 2D ndarray of each data type. This is called **consolidation**."
- "Since in practice, heterogeneous DataFrames had different types interspersed amongst their columns, the BlockManager maintains a mapping between the absolute column position and the relative position within the type-specific 2D 'block'."
- Drawbacks: "**Code complexity**: ... requires carefully constructing the precise block structure of the output DataFrame so that no further copying or consolidation will take place." "**Loss of user visibility into memory use and memory layout**: With large data sets, some 'naively' constructed DataFrame objects (e.g. from a dict of ndarrays) can produce a memory-doubling effect... consolidated blocks can result in columns having strided / non-contiguous data." "**Unavoidable consolidation**: Fairly common operations, like `read_csv`, may require a consolidation step after completion." "**Microperformance issues / indexing slowness**: since a DataFrame can be a sort of many-layered onion, many common pandas operations may weave through dozens of different functions."
- Replacement plan: "My recommendation is to decommission the BlockManager in favor of a much simpler low-level Table class... a `pandas.Table` class... In the future, there may be effort to create a native library."

### Source 3: https://dkharazi.github.io/blog/blockmanager — Internal Structure of Pandas DataFrames
**URL:** https://dkharazi.github.io/blog/blockmanager
- "A `DataFrame` object relies on underlying data structures to improve performance of row-oriented and column-oriented operations. One of these data structures includes the BlockManager."
- "The BlockManager is a memory management object that manages the internal columns of data inside a `DataFrame`. Each axis is capable of reshaping the blocks to a new set of labels. The BlockManager consolidates any blocks together with similar data types. It can also accept new blocks without copying data."
- Example:
  ```
  >>> print(df._data)
  BlockManager
  Items: Index(['c1', 'c2', 'c3'], dtype='object')
  Axis 1: RangeIndex(start=0, stop=3, step=1)
  IntBlock: slice(0, 4, 2), 2 x 3, dtype: int64
  ObjectBlock: slice(1, 2, 1), 1 x 3, dtype: object
  ```

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Columns c1 and c3 are int64 and c2 is object. c1 at position 0 and c3 at position 2 go into one IntBlock with slice(0, 4, 2); c2 at position 1 goes into an ObjectBlock with slice(1, 2, 1)."><title>Columns c1 and c3 are int64 and c2 is object. c1 at position 0 and c3 at position 2 go into one IntBlock with slice(0, 4, 2); c2 at position 1 goes into an ObjectBlock with slice(1, 2, 1).</title><desc>Columns that are not neighbours still share a block; the step in slice(0, 4, 2) picks positions 0 and 2.</desc>
<defs><marker id="d144da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d144dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same dtype, not neighbours</text>
<text class="s m" x="100" y="46" text-anchor="middle">position 0</text>
<rect class="bxa" x="50" y="54" width="100" height="44" rx="4"/>
<text class="ac" x="100" y="72.5" text-anchor="middle">c1</text>
<text class="s m" x="100" y="89.5" text-anchor="middle">int64</text>
<text class="s m" x="240" y="46" text-anchor="middle">position 1</text>
<rect class="bx" x="190" y="54" width="100" height="44" rx="4"/>
<text x="240" y="72.5" text-anchor="middle">c2</text>
<text class="s m" x="240" y="89.5" text-anchor="middle">object</text>
<text class="s m" x="380" y="46" text-anchor="middle">position 2</text>
<rect class="bxa" x="330" y="54" width="100" height="44" rx="4"/>
<text class="ac" x="380" y="72.5" text-anchor="middle">c3</text>
<text class="s m" x="380" y="89.5" text-anchor="middle">int64</text>
<rect class="bxa" x="30" y="160" width="200" height="52" rx="4"/>
<text x="130" y="182.5" text-anchor="middle">IntBlock</text>
<text class="s mono" x="130" y="199.5" text-anchor="middle">slice(0, 4, 2), 2 x 3</text>
<rect class="bx" x="270" y="160" width="180" height="52" rx="4"/>
<text x="360" y="182.5" text-anchor="middle">ObjectBlock</text>
<text class="s mono" x="360" y="199.5" text-anchor="middle">slice(1, 2, 1), 1 x 3</text>
<path class="la" d="M100,98 L110,158" marker-end="url(#d144da)"/>
<path class="la" d="M380,98 L170,158" marker-end="url(#d144da)"/>
<path class="ln" d="M240,98 L340,158" marker-end="url(#d144dn)"/>
<text class="s mono" x="240" y="240" text-anchor="middle">range(0, 4, 2) → positions 0, 2</text>
</svg>
<figcaption>Columns that are not neighbours still share a block; the step in slice(0, 4, 2) picks positions 0 and 2.</figcaption>
</figure>

- "After adding a new column of ints to the DataFrame... there are two separate IntBlocks... By calling the `consolidate()` method, we'll see consolidation of blocks of similar data types."
- "At a high level, we can think of each `DataFrame` method calling the `consolidate()` method before running its operation. In truth, it is more complicated than this."
- "Large datasets are usually read into a `DataFrame` object *naively*. Consequently, there is a memory-doubling effect that can lead to memory errors."
- "Four disadvantages: Code complexity, Loss of user visibility to memory use, Unavoidable consolidation, Microperformance issues."

## The single fact
**The DataFrame is not a dict of arrays but a block-managed layout: the BlockManager groups columns of the same dtype into continuous blocks (`IntBlock`/`FloatBlock` slices in `df._data`), consolidation is deferred and only triggered by profit-bearing operations, and its four documented drawbacks are complexity, lost memory visibility, unavoidable consolidation, and microperformance.**

## Source list
1. `uwekorn-blockmanager.md` — Uwe Korn: the one pandas internal, blocks by dtype, `_data` repr, consolidation costs
2. `mckinney-internal-architecture.md` — Wes McKinney: why BlockManager exists, consolidation, four drawbacks, replacement plan
3. `dkh-blockmanager.md` — Darius Kharazi: `_data` BlockManager repr, `IntBlock`/`ObjectBlock` slices, `consolidate()` merging, memory-doubling
