# 162 — Copy-on-write semantics

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What Copy-on-Write *is* in pandas 3.0 (every index operation and method result always **behaves as if** it were a copy, while views remain only an internal optimization, and a setitem on data shared with another object triggers an actual copy), why it matters (consistent and predictable behaviour, no more `SettingWithCopyWarning`, chained assignment never works), and how it got there (opt-in `pd.options.mode.copy_on_write = True` from pandas 1.5, fully supported from 2.1, made the default and only mode in pandas 3.0, January 2026). The bridge from item 160: Arrow-backed columns solved the storage/type question; CoW solves the mutation-question that every pandas user eventually hits.

## Deep reads

### Source 1: PDEP-7 — Consistent copy/view semantics in pandas with Copy-on-Write
**URL:** https://pandas.pydata.org/pdeps/0007-copy-on-write.html
- The rule is now exactly what pandas 3.0 states: "1. The result of *any* indexing operation (subsetting a DataFrame or Series in any way, i.e. including accessing a DataFrame column as a Series) or any method returning a new DataFrame or Series, always *behaves as if* it were a copy in terms of user API." "2. We implement Copy-on-Write (as implementation detail). This way, we can actually use views as much as possible under the hood, while ensuring the user API behaves as a copy."
- CoW works at *setitem* time: "the setitem operation ... would check if the data that is being modified is a view on another dataframe (or is being viewed by another dataframe). If it is, then we would copy the data before mutating."
- Mutations never propagate: "if you wish to not mutate df, we no longer require a defensive copy"; if the user wants to modify the parent they must do it directly in one step: `df.loc[df["A"] > 1, "A"] = 1`.
- The mechanism: "It uses weakrefs to keep track of whether the data of a Dataframe/Series are viewing the data of another (pandas) object or are being viewed by another object." Available since pandas 1.5, "significantly improved starting with pandas 2.0."
- Chained assignment will *never* work under this proposal ("`df[df['B'] > 3]['B'] = 10`"), which is why the `SettingWithCopyWarning` can be dropped.
- Methods like `rename`, `set_index`, `drop` would "continue to return new objects, but would use the shallow copy mechanism with Copy-on-Write so that ... those methods don't need to copy the data at each step."
- The proposal was designed to be backwards incompatible with a major version bump; users could opt in from 1.5 via `pd.options.mode.copy_on_write = True`.

### Source 2: pandas migration guide — Copy-on-Write (CoW)
**URL:** https://pandas.pydata.org/docs/user_guide/migration.html (formerly `copy_on_write.html`)
- "Copy-on-Write is now the default with pandas 3.0." CoW was first introduced in 1.5; "Starting from version 2.0 most of the optimizations ... are implemented and supported. All possible optimizations are supported starting from pandas 2.1."
- The `warn` mode is gone: "In pandas 2.x, a warning mode was available via `pd.options.mode.copy_on_write = "warn"`. This option is deprecated in pandas 3.0 and has no effect, as Copy-on-Write is now always enabled."
- "CoW means that any DataFrame or Series derived from another in any way always behaves as a copy. As a consequence, we can only change the values of an object through modifying the object itself."
- Lazy copy example: `df2 = df.reset_index(drop=True)` returns "a lazy copy with CoW"; modifying `df2` triggers a copy of only the data it shares with `df`. But if you reassign `df = df.reset_index(drop=True)`, "the initial object gets out of scope as soon as the result of `reset_index` is reassigned and hence `df` does not share data with any other object. No copy is necessary when modifying the object."
- "Chained assignment will consistently never work and raise a `ChainedAssignmentError` warning with CoW enabled"; `df.loc[df["bar"] > 5, "foo"] = 100` is the replacement.
- `inplace=True` on a *selected column* does not work — `df["foo"].replace(1, 5, inplace=True)` leaves `df` unchanged; write `df["foo"] = df["foo"].replace(1, 5)`.
- `df.to_numpy()` returns a read-only array when the DataFrame consists of a single array ("assignment destination is read-only").
- "Creating multiple references keeps unnecessary references alive and thus will hurt performance with Copy-on-Write."
- CoW optimizations: a "new lazy copy mechanism that defers the copy until the object in question is modified and only if this object shares data with another object... Popular examples are `DataFrame.drop()` for `axis=1` and `DataFrame.rename()`."

### Source 3: pandas 3.0 whatsnew (v3.0.0)
**URL:** https://pandas.pydata.org/docs/whatsnew/v3.0.0.html
- "The result of *any* indexing operation ... or any method returning a new DataFrame or Series, always *behaves as if* it were a copy in terms of user API." "The main goal of this change is to make the user API more consistent and predictable."
- "Before pandas 3.0, whether a derived object would be a copy or a view depended on the exact operation performed, which was often confusing."
- "Because every single indexing step now behaves as a copy, this also means that **'chained assignment'** (updating a DataFrame with multiple setitem steps) **will stop working**. Because this now consistently never works, the `SettingWithCopyWarning` is removed, and defensive `.copy()` calls to silence the warning are no longer needed."
- "A secondary goal is to improve performance by avoiding unnecessary copies... under the hood pandas will use views as much as possible, and only copy when needed to guarantee the 'behaves as a copy' behaviour (this is the actual 'copy-on-write' mechanism used as an implementation detail)."
- "Setting the option `mode.copy_on_write` no longer has any impact. The option is deprecated and will be removed in pandas 4.0."

### Source 4: pandas 3.0 release blog
**URL:** https://pandas.pydata.org/community/blog/pandas-3.0.html
- CoW is a headline highlight: "Consistent copy/view behaviour with Copy-on-Write (CoW) (a.k.a. getting rid of the `SettingWithCopyWarning`): more predictable and consistent behavior for all operations, with improved performance through avoiding unnecessary copies."
- "Copy-on-Write is now the default and only mode in pandas 3.0. This makes behavior more consistent and predictable, and avoids a lot of defensive copying (improving performance), but requires updates to certain coding patterns."
- "The most impactfull change is that **chained assignment will no longer work**. As a result, the `SettingWithCopyWarning` is also removed (since there is no longer ambiguity whether it would work or not), and defensive `.copy()` calls to silence the warning are no longer needed."
- The example: old `df["foo"][df["bar"] > 5] = ...` "might modify df (unpredictable)" vs new `df.loc[df["bar"] > 5, "foo"] = 100`.
- Upgrade path: "It is recommended to first upgrade to pandas 2.3 to get deprecation warnings for a subset of those changes."

## The single fact

**Copy-on-Write in pandas 3.0 is a rule, not a setting: any reference derived from a DataFrame or Series always behaves as a copy (never mutates the original), views are only an internal optimization tracked with weakrefs, and a setitem on shared data actually copies at mutation time; chained assignment can never work (it raises `ChainedAssignmentError`), the `SettingWithCopyWarning` is gone, and `mode.copy_on_write` is deprecated and will be removed in 4.0.**

## What is still missing

- Timing data: how often the lazy copy becomes a real one in a real workflow (no benchmarks in any source)
- The internal implementation in C/Cython (e.g. how `mgr`/`Block` managers handle the copy-on-write trigger)
- Whether the Pandas 3.0 "warn" mode captured user-visible warnings (a CSV of who got them is not public)
- The `chained_assignment` deprecation timeline for pandas 4.0 (PDEP-7's `ChainedAssignmentError` exact semantics)

## Next targets

- The `pandas 3.0` migration group: item 162/163 in `Lineage: pandas internals and beyond` (Polars / DuckDB / other post-pandas options)
- A real-world benchmark of chained `.copy()`-defensive coding vs CoW lazy copies
