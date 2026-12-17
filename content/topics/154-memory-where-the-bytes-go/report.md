# 154 — Memory — Where the Bytes Go

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Where memory lives inside a DataFrame, and how to measure it honestly. `info()` shows the total, including the index, with a display option `display.memory_usage` (default on). The reporter is `memory_usage()`, which returns a Series of per-column byte counts, and `df.memory_usage(index=False)` excludes the index. The + symbol in `info()` means "the true usage could be higher" because pandas does not count values in `dtype=object` columns. `memory_usage="deep"` counts the object values. Where the bytes really go is the underlying array (`.array`, always an ExtensionArray) or `to_numpy()` (always a NumPy array, possibly a copy for extension dtypes). If the DataFrame is homogeneous, the ndarray can be modified in place, and the changes reflect back; heterogeneous frames cannot. Categorical columns prove the numbers: a 2000-item string column costs 22000 bytes as object, 30000 as object with unique values, or 34250 as category (high cardinality is not a win).

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "The memory usage of a DataFrame (including the index) is shown when calling the info(). A configuration option, display.memory_usage (see the list of options), specifies if the DataFrame memory usage will be displayed when invoking the info() method."
- Example: `df.info()` → "memory usage: 284.1+ KB" — "The + symbol indicates that the true memory usage could be higher, because pandas does not count the memory used by values in columns with dtype=object."
- "Passing memory_usage='deep' will enable a more accurate memory usage report, accounting for the full usage of the contained objects."
- `df.info(memory_usage="deep")` → "memory usage: 420.8 KB."
- "The memory usage of each column can be found by calling the memory_usage() method. This returns a Series with an index represented by column names and memory usage of each column shown in bytes."
- `df.memory_usage()` → Index 132, int64 40000, float64 40000, datetime64[ns] 40000, timedelta64[ns] 40000, complex128 80000, object 40000, bool 5000, categorical 5800; `df.memory_usage().sum()` → 290932.
- `df.memory_usage(index=False)` → excludes the index.
- "The memory usage displayed by the info() method utilizes the memory_usage() method to determine the memory usage of a DataFrame while also formatting the output in human-readable units (base-2 representation; i.e. 1KB = 1024 bytes)."
- "Storing lists inside a DataFrame or Series": "a column containing lists has object dtype: each cell holds a reference to a separate Python object, so the column uses far more memory than a native-dtype column and no operation on it can use pandas' vectorized code paths. Because lists are not hashable, such a column also cannot be used as a group or merge key..."

### Source 2: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "pandas objects (Index, Series, DataFrame) can be thought of as containers for arrays, which hold the actual data and do the actual computation. For many types, the underlying array is a numpy.ndarray."
- "To get the actual data inside a Index or Series, use the .array property. array will always be an ExtensionArray."
- "If you know you need a NumPy array, use to_numpy() or numpy.asarray()."
- "When the Series or Index is backed by an ExtensionArray, to_numpy() may involve copying data and coercing values."
- "When your DataFrame contains homogeneous data, the ndarray can actually be modified in-place, and the changes will be reflected in the data structure. For heterogeneous data (e.g. some of the DataFrame's columns are not all the same dtype), this will not be the case."
- "DataFrame.values ... When your DataFrame contains a mixture of data types, DataFrame.values may involve copying data and coercing values to a common dtype, a relatively expensive operation. DataFrame.to_numpy(), being a method, makes it clearer that the returned NumPy array may not be a view on the same data in the DataFrame."
- Warning: "Series.values may return a NumPy array or the extension array."

### Source 3: https://pandas.pydata.org/docs/user_guide/categorical.html
**URL:** https://pandas.pydata.org/docs/user_guide/categorical.html
- "The memory usage of a Categorical is proportional to the number of categories plus the length of the data."
- Low cardinality: `s = pd.Series(["foo", "bar"] * 1000)` → "object dtype: s.nbytes" → 22000; "category dtype: s.astype('category').nbytes" → 2023. 22000 → 2023 bytes.
- High cardinality: `s = pd.Series(["foo%04d" % i for i in range(2000)])` → "object dtype: s.nbytes" → 30000; "category dtype: s.astype('category').nbytes" → 34250. 30000 → 34250, the categorical is bigger.
- "All values of categorical data are either in categories or np.nan. Order is defined by the order of categories, not lexical order of the values."

## The single fact
**info() (+), memory_usage() per-column, memory_usage="deep" for object columns, .array for the ExtensionArray, to_numpy() for NumPy; a small unique set wins as category, a big one loses.**

## Source list
1. `gotchas.md` — info(), memory_usage(), the + symbol, deep, memory_usage() per column, storing lists
2. `basics.md` — underlying arrays, .array vs to_numpy(), views and copies, homogeneous vs heterogeneous
3. `categorical.md` — categorical memory: 22000 → 2023 low, 30000 → 34250 high cardinality
