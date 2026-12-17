# 150 — Merge — Hash Joins, Row Explosions, and Defensive Coding

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Merge from SQL theory and back: `pd.merge` implements the SQL joins — inner, left, right, outer, and cross — plus `join()` (table alignment on labels) and `concat()` (row-plus-column stacking). A many-to-many join on duplicated keys explodes to the Cartesian product of the rows, which the docs warn "significantly increase the dimensions of the result and can cause a memory overflow." Defensive coding: `validate=` declares the expected key relationship (`one_to_one`, `one_to_many`, `many_to_one`, `many_to_many`) before the join runs, and `indicator=True` appends a `_merge` column (`left_only`, `right_only`, `both`) reporting where each row came from. Under the hood, the merge is a hash join: build the hash table on the smaller relation, probe the other.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/merging.html — Joined: merge types, how, Cartesian product
**URL:** https://pandas.pydata.org/docs/user_guide/merging.html
- "`merge()` performs join operations similar to relational databases like SQL."
- "one-to-one: joining two DataFrame objects on their indexes which must contain unique values. many-to-one: joining a unique index to one or more columns in a different DataFrame. many-to-many: joining columns on columns."
- "For a many-to-many join, if a key combination appears more than once in both tables, the DataFrame will have the Cartesian product of the associated data."
- The `how` table: "left — LEFT OUTER JOIN — Use keys from left frame only; right — RIGHT OUTER JOIN — Use keys from right frame only; outer — FULL OUTER JOIN — Use union of keys from both frames; inner — INNER JOIN — Use intersection of keys from both frames; cross — CROSS JOIN — Create the cartesian product of rows of both frames."
- "When joining columns on columns, potentially a many-to-many join, any indexes on the passed DataFrame objects will be discarded."
- The suffix example: `pd.merge(left, right, on="k")` on an overlapping value column `v` produces `v_x` and `v_y` columns.
- "Note: Merging on duplicate keys significantly increase the dimensions of the result and can cause a memory overflow."

### Source 2: https://pandas.pydata.org/docs/user_guide/merging.html — validate + indicator
**URL:** https://pandas.pydata.org/docs/user_guide/merging.html
- "The `validate` argument checks whether the uniqueness of merge keys. Key uniqueness is checked before merge operations and can protect against memory overflows and unexpected key duplication."
- "`pd.merge(left, right, on="B", how="outer", validate="one_to_one")`" raises `MergeError: Merge keys are not unique in right dataset; not a one-to-one merge`.
- "If the user is aware of the duplicates in the right DataFrame, one can use `validate='one_to_many'`, which will not raise an exception."
- "`indicator=True` makes `merge` add a Categorical-type column called `_merge` taking values: `left_only`, `right_only`, `both`."
- Example: `pd.merge(df1, df2, on="col1", how="outer", indicator=True)` produces `left_only`, `both`, `right_only` rows with NaN where the key is not in the other frame.

### Source 3: https://en.wikipedia.org/wiki/Hash_join — The hash join algorithm
**URL:** https://en.wikipedia.org/wiki/Hash_join
- "A hash join is a type of join algorithm implemented by database server, using hashing — placing data into hash tables, as a part of the join process."
- "It is more efficient when the IN table is larger than the FROM table."
- "This algorithm then loads pairs of partitions into memory, builds a hash table for the smaller partitioned relation, and probes the other relation for matches with the current hash table. Because the partitions were formed by hashing on the join key, it must be the case that any join output tuples come from the same pair of partitions."

## The single fact
**Merge implements the SQL joins with a hash-join model (build/probe); a many-to-many join explodes to a Cartesian product; `validate` and `indicator` are the two defensive guards.**

## Source list
1. `pandas-merging-join-types.md` — join types, `how`, Cartesian product
2. `pandas-merging-validate.md` — validate + indicator
3. `wikipedia-hash-join.md` — the two-phase hash join algorithm
