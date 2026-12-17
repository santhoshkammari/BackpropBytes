# 146 — The Index Trap — loc, iloc, and Alignment

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
The index trap lives in the label-vs-position distinction: `.loc` is label-based (integers are labels, not positions), `.iloc` is integer position-based, and pandas aligns all axes when setting anything from `.loc`. The trap: `df.loc[:, ['B','A']] = df[['A','B']]` is a no-op — the labels B and A map back to B and A on the left, so A and B swap names back. The swap only happens with `.to_numpy()` (raw values, no labels). `.iloc` assignment does not align (positional semantics). The same label-vs-value logic governs the `in` operator, which tests membership in the index/labels (not in the values) and in a DataFrame tests the column axis, and boolean truthiness, which is ambiguous — use `any()`/`all()`.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/indexing.html — Indexing and selecting data
**URL:** https://pandas.pydata.org/docs/user_guide/indexing.html
- "`loc` is primarily label based, but may also be used with a boolean array. `.loc` will raise `KeyError` when the items are not found." Inputs: single label, list of labels, slice with labels (start and stop both included), boolean array, callable.
- "`iloc` is primarily integer position based (from `0` to `length-1` of the axis)... a slice object with ints `1:7`... will raise `IndexError` if a requested indexer is out-of-bounds (this conforms with Python/NumPy slice semantics)."
- "Warning: pandas aligns all AXES when setting `Series` and `DataFrame` from `.loc`... `df.loc[:, ['B', 'A']] = df[['A', 'B']]`" leaves df unchanged.
- "The correct way to swap column values is by using raw values: `df.loc[:, ['B', 'A']] = df[['A', 'B']].to_numpy()`."
- "pandas does not align AXES when setting `Series` and `DataFrame` from `.iloc` because `.iloc` operates by position. `df.iloc[:, [1, 0]] = df[['A', 'B']]` DOES modify df."

### Source 2: https://pandas.pydata.org/docs/user_guide/gotchas.html — Frequently Asked Questions (FAQ)
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Using the Python `in` operator on a `Series` tests for membership in the **index**, not membership among the values: `2 in s` is False, `'b' in s` is True."
- "For `DataFrame` objects, likewise, `in` applies to the column axis, testing for membership in the list of column names."
- "pandas follows the NumPy convention of raising an error when you try to convert something to a `bool`: `if pd.Series([False, True, False]):` raises ValueError: 'The truth value of a Series is ambiguous'."
- "Use `any()`, `all()` or `empty()`" to choose explicitly.

### Source 3: https://pandas.pydata.org/docs/user_guide/dsintro.html — Intro to data structures
**URL:** https://pandas.pydata.org/docs/user_guide/dsintro.html
- "Fundamentally, data alignment is intrinsic. The link between labels and data will not be broken unless done so explicitly by you."
- "Data alignment between DataFrame objects automatically align on both the columns and the index (row labels). Again, the resulting object will have the union of the column and row labels."
- "DataFrame is not intended to work exactly like a 2-dimensional NumPy ndarray."

## The single fact
**loc aligns by label (so label-position assignment is a no-op), iloc aligns by position (so it works), and the alignment axiom itself is the reason the trap exists.**

## Source list
1. `pandas-indexing.md` — loc/iloc semantics, alignment warnings, .to_numpy() swap
2. `pandas-gotchas-index.md` — `in` tests index membership, truthiness ambiguity
3. `pandas-dsintro-alignment.md` — data alignment is intrinsic
