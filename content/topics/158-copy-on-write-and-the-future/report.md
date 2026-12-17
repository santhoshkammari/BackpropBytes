# 158 — Copy-on-Write and the Future

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Copy-on-Write (CoW) was first introduced in pandas 1.5.0, most optimizations landed in 2.0, all in 2.1, and CoW is the only mode in 3.0. Before CoW, `subset = df["foo"]; subset.iloc[0] = 100` silently mutated `df` — "the exact behavior was hard to predict." CoW makes every derived object behave as a copy: mutating `subset` leaves `df` unchanged, `df["foo"]` returns a new object every time, and `to_numpy()` returns a read-only view. Chained assignment "will never work" (`ChainedAssignmentError`), as do `df["foo"].replace(1, 5, inplace=True)` (mutating a selected column) and attrs set on a selected column (they do not persist). Constructors copy NumPy arrays by default (use `copy=False` for the old behavior). The 2.0 news: the lazy-copy mechanism defers copies until a modification, and drop/rename now return views under CoW. The 3.0 change also made the default string dtype pyarrow-backed, with a behavior history where NaN replaced pd.NA in str columns, setitem to non-strings raises, and invalid unicode errors surface with pyarrow under the hood.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/migration.html
**URL:** https://pandas.pydata.org/docs/user_guide/migration.html
- "Copy-on-Write is now the default with pandas 3.0."
- "Copy-on-Write was first introduced in version 1.5.0. Starting from version 2.0 most of the optimizations that become possible through CoW are implemented and supported. All possible optimizations are supported starting from pandas 2.1."
- "CoW will lead to more predictable behavior since it is not possible to update more than one object with one statement, e.g. indexing operations or methods won't have side-effects."
- Previous behavior: "some operations return views while other return copies. Depending on the result of the operation, mutating one object might accidentally mutate another" — `df["foo"]; subset.iloc[0] = 100; df` shows foo=100.
- New behavior: "Copy-on-Write solves accidentally modifying more than one object, it explicitly disallows this. df is unchanged."
- "Copy-on-Write is the default and only mode in pandas 3.0. This means that users need to migrate their code to be compliant with CoW rules."
- "In pandas 2.x, a warning mode was available via pd.options.mode.copy_on_write = 'warn'. This option is deprecated in pandas 3.0 and has no effect."
- Chained assignment will never work: `df['foo'][df['bar'] > 5] = 100` — use `df.loc[df['bar'] > 5, 'foo'] = 100`.
- Read-only NumPy arrays: `ser.to_numpy()` returns read-only; `arr[0,0] = 100` → ValueError. Making it writeable circumvents CoW.
- Only one pandas object is updated at once: "This is not possible anymore with CoW, since the CoW rules explicitly forbid this." `df['foo'].replace(1, 5, inplace=True)` on the original frame — a different alternative: `df["foo"] = df["foo"].replace(1, 5)`.
- "Attributes set on a selected column do not persist": "Selecting a column now returns a new Series object each time rather than a cached one."
- "Constructors now copy NumPy arrays by default... You can set copy=False to avoid this copy."
- "CoW means that any DataFrame or Series derived from another in any way always behaves as a copy." The reset_index example — lazy copy, only the changed rows are copied when modified.
- "Creating multiple references keeps unnecessary references alive and thus will hurt performance with Copy-on-Write."
- "A new lazy copy mechanism that defers the copy until the object in question is modified and only if this object shares data with another object. This mechanism was added to methods that don't require a copy of the underlying data. Popular examples are DataFrame.drop() for axis=1 and DataFrame.rename()."
- "These methods return views when Copy-on-Write is enabled, which provides a significant performance improvement compared to the regular execution."
- New string dtype: 3.0 uses pyarrow under the hood; 2.3 opt-in via `pd.options.future.infer_string = True`; missing sentinel is always NaN; `ser.dtype == "object"` is false; setitem non-string raises; `Series.values` returns ArrowStringArray; `astype(str)` preserves missing.

### Source 2: https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
**URL:** https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
- "A new lazy copy mechanism that defers the copy until the object in question is modified was added to the methods listed in Copy-on-Write optimizations. These methods return views when Copy-on-Write is enabled."
- "Accessing a single column of a DataFrame as a Series (e.g. df['col']) now always returns a new object every time it is constructed when Copy-on-Write is enabled (not returning multiple times an identical, cached Series object)."
- Lazy-copy in Series/DataFrame constructors with copy=False.
- "The DataFrame and Series constructors, when constructing from a NumPy array, will now copy the array by default to avoid mutating the DataFrame/Series when mutating the array. Specify copy=False to get the old behavior."
- "Trying to set values using chained assignment (for example, df['a'][1:3] = 0) will now always raise a warning when Copy-on-Write is enabled."
- "Copy-on-Write can be enabled through one of: pd.set_option('mode.copy_on_write', True) or pd.options.mode.copy_on_write = True."
- "Alternatively, copy on write can be enabled locally through: with pd.option_context("mode.copy_on_write", True): ..."

### Source 3: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "When your DataFrame contains homogeneous data, the ndarray can actually be modified in-place, and the changes will be reflected in the data structure." — the old view behavior CoW removed.
- "If a DataFrame contains a mixture of data types, this will not be the case."
- "DataFrame.values ... may involve copying data and coercing values to a common dtype, a relatively expensive operation."
- "Series.values may return a NumPy array or the extension array" — the deprecation path to `.array` and `.to_numpy()`.

## The single fact
**CoW: 1.5.0 → 2.0 optimizes → 3.0 is the only mode. Every derived object is a copy, `to_numpy()` is read-only, chained assignment never works, and the old "homogeneous → in-place" note was the first thing it removed.**

## Source list
1. `migration.md` — the full history, rules, migration classes (chained assignment, read-only arrays, one-object, attrs, constructor copy), lazy-copy optimizations, new string dtype
2. `whatsnew2.md` — the 2.0 changes: lazy copy, df["col"] new-object, constructor rules, chained-assignment warning, enable options
3. `basics.md` — the pre-CoW view note ("homogeneous data can be modified in-place"), .array/to_numpy deprecation
