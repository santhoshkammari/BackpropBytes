# Band D — pandas, SQL and production design

Q46–Q59. The data layer: indexes that lie, merges that duplicate, NULLs that swallow rows, and three design questions.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two small tables. On the left, with index 10, 20, 30, loc[20] and iloc[1] both select the middle row. On the right, with index 20, 10, 30, loc[20] selects the first row while iloc[1] selects the second, so the two styles diverge.">
<text class="h" x="240" y="20" text-anchor="middle">loc uses labels, iloc uses positions</text>
<text class="s m" x="115" y="46" text-anchor="middle">index 10, 20, 30</text>
<text class="s m" x="365" y="46" text-anchor="middle">index 20, 10, 30</text>
<rect class="bx" x="85" y="56" width="60" height="30"/><rect class="bxo" x="85" y="86" width="60" height="30"/><rect class="bx" x="85" y="116" width="60" height="30"/>
<text class="s" x="115" y="76" text-anchor="middle">2</text><text class="s" x="115" y="106" text-anchor="middle">4</text><text class="s" x="115" y="136" text-anchor="middle">6</text>
<text class="s m" x="78" y="76" text-anchor="end">10</text><text class="s m" x="78" y="106" text-anchor="end">20</text><text class="s m" x="78" y="136" text-anchor="end">30</text>
<rect class="bx" x="325" y="56" width="60" height="30"/><rect class="bx" x="325" y="86" width="60" height="30"/><rect class="bx" x="325" y="116" width="60" height="30"/>
<rect class="bxa" x="325" y="56" width="60" height="30"/><rect class="bxw" x="325" y="86" width="60" height="30"/>
<text class="s" x="355" y="76" text-anchor="middle">2</text><text class="s" x="355" y="106" text-anchor="middle">4</text><text class="s" x="355" y="136" text-anchor="middle">6</text>
<text class="s m" x="318" y="76" text-anchor="end">20</text><text class="s m" x="318" y="106" text-anchor="end">10</text><text class="s m" x="318" y="136" text-anchor="end">30</text>
<text class="s" x="115" y="176" text-anchor="middle">loc[20] and iloc[1]</text>
<text class="s" x="115" y="194" text-anchor="middle">pick the same row</text>
<text class="s ac" x="365" y="176" text-anchor="middle">loc[20] → first row</text>
<text class="s wa" x="365" y="194" text-anchor="middle">iloc[1] → second row</text>
<text class="s m" x="240" y="228" text-anchor="middle">A label is a value in the index; a position is where it sits.</text>
<text class="s m" x="240" y="244" text-anchor="middle">Sort or filter the frame and the two stop agreeing.</text>
</svg>
<figcaption>Same table, two coordinate systems: labels versus zero-based positions.</figcaption>
</figure>

### 46. What is a DataFrame, and when do `loc` and `iloc` differ? (concept)

Think of it as a dict of like-indexed Series: columns of arrays plus a row index. Operations align on labels, not position, so `df["a"] + series` matches the series index against the frame index and produces NaN where labels do not match. `.loc` is label-based and its slices include the stop label; `.iloc` is zero-based positional and follows Python slice rules. They agree only while the index is in order. `in` on a Series tests the index, not the values, and `if series:` raises because truth is ambiguous; use `.any()`, `.all()` or `.empty`.

**Learn:** [The DataFrame model](../learn/30-the-dataframe-model.html)

### 47. What was SettingWithCopyWarning, and what changed with copy-on-write? (concept)

Before pandas 3, a chained assignment such as `sub = df[df.a > 1]; sub["c"] = 1` might modify `df` or only a temporary, depending on whether the intermediate was a view or a copy, hence the warning. Copy-on-Write (opt-in from 1.5, fully in 2.1, the only mode in 3.0) makes every derived object behave like a copy: chained assignment never updates the parent, and `df.loc[mask, "c"] = 1` is the one-step way to modify the original. Under CoW, copies happen lazily on write, and `to_numpy()` can be read-only. `inplace=True` on a derived object does not update the parent either.

**Learn:** [Lineage: pandas internals and beyond](../learn/34-lineage-pandas-internals-and-beyond.html)

### 48. How many kinds of missing value does pandas have? (concept)

Four sentinels: `np.nan` (float), `pd.NaT` (datetime/timedelta), `None` (object), and `pd.NA` (nullable dtypes such as `Int64`, `boolean`, `string`). `isna()`/`notna()` recognise all of them; `==` recognises none. An integer column with one NaN is promoted to float64 (or use the nullable `Int64`), which is why IDs suddenly become `100.0`. `pd.NA` uses three-valued logic: `pd.NA == 1` is `<NA>`, and `bool(pd.NA)` raises. `sum()` treats NA as 0, `mean()` skips it by default, `.str.contains` returns NaN for missing rows unless `na=False`. Decide per column whether to fill, interpolate or drop, and never fill a price with 0.

**Learn:** [Missing data](../learn/32-missing-data.html)

### 49. What do you always check after a merge? (coding)

Row count, key uniqueness, and what matched. `validate="one_to_one"` (or `one_to_many`, `many_to_one`, `many_to_many`) raises `MergeError` if the data violates your assumption, and `indicator=True` records `both`, `left_only` or `right_only`:

```python
out = orders.merge(customers, on="customer_id", how="left",
                   validate="many_to_one", indicator=True)
assert len(out) == len(orders)          # no row explosion
assert (out["_merge"] == "both").all()  # every order matched
```

A duplicated key on either side multiplies rows (m × n), silently inflating sums. Set `suffixes=`, and avoid merging on floats or on strings built differently on each side.

**Learn:** [Workflow](../learn/31-workflow.html)

### 50. `agg` vs `transform` vs `apply` on a GroupBy? (concept)

`agg` reduces each group to one row; `transform` returns the same shape as the input, aligned to the original index, so `df["share"] = df["v"] / df.groupby("k")["v"].transform("sum")` broadcasts a group total back to every row. `apply` is the general split–apply–combine and runs a Python function per group (slow, and can reshape the result unpredictably), while `filter` keeps whole groups. Built-in `agg`/`transform` strings are implemented in C and much faster than a Python UDF. A UDF must not mutate the group it receives; it may be a copy.

**Learn:** [Workflow](../learn/31-workflow.html)

### 51. Why is `apply(axis=1)` slow, and when does `category` pay off? (coding)

`df.apply(f, axis=1)` constructs a Series per row and calls Python per row, so it pays boxing and interpreter overhead at every step; a measured 1,000-row frame made 617,888 calls. Prefer whole-column expressions, `.str` accessors, `np.select`/`np.where`, or `groupby.transform`; when you truly need a loop, `itertuples` or `zip` over plain arrays is faster. `category` stores small integer codes plus one dictionary of levels, so a low-cardinality string column shrinks (10,000 rows measured 10 KB against 616 KB for object dtype). Use it for group/merge keys and repeated strings, but beware comparisons against unseen categories and remember object columns of lists are neither vectorizable nor hashable.

**Learn:** [Memory and performance](../learn/33-memory-and-performance.html)

### 52. matplotlib, seaborn or plotly: how do you choose? (concept)

matplotlib is the low-level engine: full control, publication-quality static figures, the base every other Python plotting library builds on. seaborn adds statistical defaults (tidy DataFrames, confidence bands, categorical plots) and a better default look, good for exploration and quick EDA. plotly is interactive (hover, zoom, HTML output), good for dashboards and sharing, at the cost of a heavier payload and less print fidelity. Rule of thumb: explore with seaborn, fine-tune a static figure in matplotlib, ship interactive with plotly.

**Learn:** [Plotting: matplotlib → seaborn → plotly](../learn/35-plotting-matplotlib-seaborn-plotly.html)

### 53. How does NULL behave in joins and in `NOT IN`? (concept)

NULL means unknown, so `v = NULL` and `v <> NULL` are never true; use `IS NULL` / `IS NOT NULL`. `NOT IN (10, NULL)` returns no rows at all, even for rows whose value is 9, because the comparison becomes unknown. Use `NOT EXISTS` or filter the NULLs. `COUNT(*)` counts rows while `COUNT(v)` counts non-NULL values, and `SUM`/`AVG` skip NULLs (AVG divides by the non-NULL count). A LEFT JOIN produces NULLs on the right side; a WHERE condition on a right-side column silently turns it back into an inner join unless you allow NULL.

**Learn:** [SQL for ML](../learn/36-sql-for-ml.html)

### 54. When do you reach for a window function instead of GROUP BY? (concept)

When you need a per-row value that depends on its group or its neighbors without collapsing rows: running totals (`SUM(v) OVER (ORDER BY day)`), rank within a group (`RANK`/`DENSE_RANK`/`ROW_NUMBER`), deduplication (`ROW_NUMBER() OVER (PARTITION BY key ORDER BY updated_at DESC) = 1`), lags/leads, or percent-of-group. GROUP BY gives one row per group; a window gives one row per input row. Logical evaluation order is FROM/WHERE → GROUP BY/HAVING → window → SELECT/DISTINCT/ORDER BY/LIMIT, so you cannot filter on a window alias in WHERE; wrap it in a CTE or subquery.

**Learn:** [SQL for ML](../learn/36-sql-for-ml.html)

### 55. How do indexes help, and how do you check that one is used? (system design)

A B-tree index makes equality and range lookups O(log n) instead of a full scan, at the cost of disk, memory and slower writes. A composite index `(a, b)` serves predicates on `a` or `a, b`, but not `b` alone (leftmost-prefix rule). Run `EXPLAIN ANALYZE` and look at the actual plan, rows and time: a sequential scan is the correct choice for a small table or a low-selectivity predicate, so seeing one is not automatically a bug. Index the columns used by WHERE, JOIN and ORDER BY, not every column. Other types: Hash (equality), GIN (JSONB, arrays), BRIN (huge ordered tables), GiST (geometric/range).

**Learn:** [SQL for ML](../learn/36-sql-for-ml.html)

### 56. Why must SQL use parameters instead of f-strings? (concept)

Because string interpolation turns data into code. `"SELECT * FROM users WHERE name = '%s'" % name` with `name = "x' OR 1=1 --"` changes the query's logic. Driver placeholders send the value separately from the SQL text, so it is never parsed as SQL, and they also handle quoting and types correctly:

```python
cur.execute("SELECT * FROM users WHERE name = %s", (name,))   # psycopg
cur.execute("SELECT * FROM users WHERE name = ?", (name,))    # sqlite
```

Identifiers (table or column names) cannot be parameters; validate them against an allowlist. Give the application the least database privilege it needs.

**Learn:** [SQL for ML](../learn/36-sql-for-ml.html)

### 57. Design a batch pipeline for 1 TB of logs on one machine. (system design)

Clarify: daily aggregate, one machine, memory limit, must be reprocessable. Never load the whole file. Stream it in chunks (`pd.read_csv(..., chunksize=...)` or a PyArrow dataset), project only needed columns, parse and filter early, aggregate per chunk into partial sums, then combine the partials (aggregation is associative; use integer counts or float64, not float32 accumulation). Write partitioned Parquet atomically, keep row counts and checksums, and run ad-hoc queries with DuckDB or Polars. Peak memory is O(chunk), not O(data). Make partitions idempotent so a re-run replaces rather than appends.

**Learn:** [Memory and performance](../learn/33-memory-and-performance.html)

### 58. The GPU is idle during training. Debug the data pipeline. (system design)

Measure first: time per batch against step time and watch GPU utilization; if the GPU waits on data, the loader is the bottleneck. Then, in order: raise `num_workers` (up to core count), turn on `pin_memory` and `.to(device, non_blocking=True)`, keep the prefetch queue full, move decode/resize to the GPU if that is cheaper, and cache preprocessed shards (Parquet/WebDataset) instead of re-parsing raw files. Avoid Python per-sample loops; use vectorized transforms. Each worker holds a copy of the dataset, so watch RAM and file handles. `persistent_workers=True` saves respawn cost per epoch. Re-measure after each change: the goal is the GPU becoming the bottleneck.

**Learn:** [Applied: feeding the training loop](../learn/19-applied-feeding-the-training-loop.html)

### 59. Design a service that serves a pandas-based model to many requests. (system design)

The GIL is the constraint: threads running pandas feature code take turns, so a thread pool does not scale CPU-bound prediction. Use several worker processes (gunicorn/uvicorn workers), preload the model per worker (fork shares read-only pages copy-on-write), and keep requests stateless. Avoid `read_csv` or model fitting per request; parse input into the right dtypes once, build features with vectorized operations, and reuse a compiled pipeline. If the heavy part is a BLAS call, it may release the GIL and threads can help; pandas row logic will not. Add batching for small requests, cache repeated features, cap payload size, and watch p99 latency and per-worker memory, not only throughput. If threads are still required, a free-threaded build is an option, with locks.

**Learn:** [The three classic tools](../learn/17-the-three-classic-tools.html)
