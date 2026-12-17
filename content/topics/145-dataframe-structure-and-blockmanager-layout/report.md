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
- "To find how the DataFrame is stored in memory, we can look at its internal storage object `df._data`... As expected, the DataFrame contains three blocks, one for each dtype."
- "df = pd.DataFrame({'int64_1': ..., 'int64_2': ..., 'int32_1': ..., 'float64_1': ...}). To find how the DataFrame is stored in memory, we look at `df['int64_1'].values.base` — the same base for both int64 columns."
- "Block consolidation is not triggered immediately on assignment. Instead, it is delayed until an operation that benefits from it. This has the advantage that adding column-by-column to your DataFrame doesn't result in an enormous amount of copying."
- "If you add a column of the same type though and consolidation is triggered, a new block of the size of `n + 1` is created. Afterwards, the data from the existing columns and the data from the new column is copied in."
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
