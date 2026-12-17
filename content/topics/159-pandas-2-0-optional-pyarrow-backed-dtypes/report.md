# 159 — ⊕ pandas 2.0 (2023) — optional PyArrow-backed dtypes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
pandas 2.0 added the `dtype_backend` keyword to 20 functions and 2 conversion methods. With `dtype_backend="numpy_nullable"` you get nullable Int64/Float64/boolean dtypes. With `dtype_backend="pyarrow"` you get ArrowDtype columns: `int64[pyarrow]`, `double[pyarrow]`, `bool[pyarrow]`, `string[pyarrow]`, `null[pyarrow]`. The 20 functions are: read_csv, read_clipboard, read_fwf, read_excel, read_html, read_xml, read_json, read_sql, read_sql_query, read_sql_table, read_parquet, read_orc, read_feather, read_spss, to_numeric, DataFrame.convert_dtypes, Series.convert_dtypes. This bookkeeping mattered to the new string dtype: pandas 3.0 made the default string dtype a pyarrow-backed dtype, using pyarrow under the hood when installed (falling back to object dtype otherwise), and `pd.options.future.infer_string = True` let you test the new string dtype on 2.3. The 3.0 string dtype keeps things different in one dimension: `ser.dtype == "object"` is now False for a str column, None becomes NaN, setitem to non-strings raises, and `Series.values` returns an `ArrowStringArray` while `Series.to_numpy()` returns a NumPy array. The 2.0 dtype_backend keyword was the opt-in path into that future. The memory baseline it answers: object columns hide their cell cost (the + symbol in `df.info()`), and `df.memory_usage("deep")` is required before the object columns can be compared honestly at all.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
**URL:** https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
- "The following functions gained a new keyword dtype_backend" ([GH 36712]): read_csv, read_clipboard, read_fwf, read_excel, read_html, read_xml, read_json, read_sql, read_sql_query, read_sql_table, read_parquet, read_orc, read_feather, read_spss, to_numeric, DataFrame.convert_dtypes, Series.convert_dtypes.
- "When this option is set to 'numpy_nullable' it will return a DataFrame that is backed by nullable dtypes."
- "When this keyword is set to 'pyarrow', then these functions will return pyarrow-backed nullable ArrowDtype DataFrames":
  - The same 20 functions list, repeated.
- Example: `pd.read_csv(data, dtype_backend="pyarrow")` → `a int64[pyarrow], b double[pyarrow], c bool[pyarrow], d string[pyarrow], e int64[pyarrow], f double[pyarrow], g bool[pyarrow], h string[pyarrow], i null[pyarrow]`.
- Same with `engine="pyarrow"`: identical dtypes.

### Source 2: https://pandas.pydata.org/docs/user_guide/migration.html
**URL:** https://pandas.pydata.org/docs/user_guide/migration.html
- "The upcoming pandas 3.0 release introduces a new, default string data type."
- "This new dtype is already available in the pandas 2.3 release, and you can enable it with: `pd.options.future.infer_string = True`."
- "This new string dtype will use the `pyarrow` package by default, if installed (and otherwise it uses object dtype under the hood as a fallback)."
- `pd.Series(["a", "b", None])` → dtype `str`; `pd.Series(["a", "b", None], dtype="str")` → same.
- "Missing values with the new string dtype are always represented as NaN (`np.nan`)."
- "It will raise an error if you try to store a non-string value in it": `ser[1] = 2.5` → TypeError.
- Behavior differences: `ser.dtype == "object"` → False now; use `pd.api.types.is_string_dtype(ser.dtype)` for 2.x/3.x compatible code. None coerced to NaN. `Series.values` → `<ArrowStringArray> ['a', 'b', nan]` instead of a NumPy array. `astype(str)` no longer stringifies missing values.
- "For existing users of the nullable StringDtype: you can continue to do so without change." The migration guide applies to code currently using object dtype for string data.

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "The memory usage of a DataFrame (including the index) is shown when calling the info(). A configuration option, display.memory_usage, specifies if the DataFrame memory usage will be displayed when invoking the info() method."
- Example: `df.info()` → "memory usage: 284.1+ KB" — "The + symbol indicates that the true memory usage could be higher, because pandas does not count the memory used by values in columns with dtype=object."
- "Passing memory_usage='deep' will enable a more accurate memory usage report, accounting for the full usage of the contained objects."
- `df.info(memory_usage="deep")` → "memory usage: 420.8 KB."
- "The memory usage of each column can be found by calling the memory_usage() method."
- `df.memory_usage()` → int64 40000, float64 40000, datetime64[ns] 40000, timedelta64[ns] 40000, complex128 80000, object 40000, bool 5000, categorical 5800; sum 290932.
- "Storing lists inside a DataFrame or Series: ... a column containing lists has object dtype: each cell holds a reference to a separate Python object, so the column uses far more memory than a native-dtype column and no operation on it can use pandas' vectorized code paths. Because lists are not hashable, such a column also cannot be used as a group or merge key, and methods that need to hash the values, like drop_duplicates(), raise a TypeError."

## The single fact
**dtype_backend first appeared in 20 functions in pandas 2.0. "pyarrow" gives ArrowDtype columns; "numpy_nullable" gives nullable dtypes. In 3.0 that decision went default: the string dtype is pyarrow-backed.**

## Source list
1. `whatsnew2.md` — the 2.0 dtype_backend keyword, the 20-function list, the ArrowDtype output example
2. `migration-newstring.md` — 3.0 default string dtype uses pyarrow under the hood, 2.3 opt-in, behavior differences
3. `gotchas.md` — the object-dtype memory baseline (the + symbol, deep) that dtype_backend's compact columns answered
