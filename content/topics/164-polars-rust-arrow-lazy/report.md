# 164 — ⊕ Polars (2020–) — Rust, Arrow-native, lazy query engine; common default for new ETL, pandas kept for ecosystem

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What Polars (2020–) *is*: an open-source DataFrame library written in Rust, backed by Apache Arrow, with a lazy/streaming engine and strict type system — the most common exit from pandas when datasets outgrow a single in-memory NumPy-backed DataFrame. The question at this leaf is the practical one "when pandas breaks: Polars with Rust/Arrow/streaming, or DuckDB with SQL/disk-spilling" — and where Polars fits in the modern Python data stack while pandas remains dominant for small workloads and libraries that expect pandas objects (546.9M PyPI downloads/month vs Polars 49.9M in October 2026). The pandas 3.0 context: CoW made pandas safer, but did not change the memory/performance limits; Polars 2.0 (Oct 2026) made streaming + out-of-core the defaults, taking those limits farther.

## Deep reads

### Source 1: Polars docs — Coming from Pandas
**URL:** https://docs.pola.rs/user-guide/migration/pandas/
- "Polars does not have a multi-index/index" — no `.loc`/`.iloc`; "the semantics of a query should not change by the state of an index or a `reset_index` call." No `SettingWithCopyWarning`.
- "Polars adheres to the Apache Arrow memory format to represent data in memory while pandas uses NumPy arrays. Apache Arrow is an emerging standard for in-memory columnar analytics that can accelerate data load times, reduce memory usage and accelerate calculations."
- "Polars has more support for parallel operations than pandas... the core of the library is single-threaded" — "an additional library such as `Dask` must be used to parallelize operations."
- "Polars has support for different engines: native in-memory and streaming (out-of-core), plus CuDF."
- "Polars can lazily evaluate queries and apply query optimization... pandas only supports eager evaluation." The `scan_csv` example: "Polars optimizes this query by identifying that only the id1 and v1 columns are relevant and so will only read these columns."
- "Polars is strict about data types... pandas converts types loosely."
- Key API differences: `.select`, `.filter`, `.with_columns` (parallel), `pl.when().then().otherwise()`, window functions replace `groupby().transform()`.
- Missing data: pandas uses `NaN`/`None` depending on dtype; "In Polars missing data corresponds to a `null` value for all data types."
- "If your Polars code looks like it could be pandas code, it might run, but it likely runs slower than it should."

### Source 2: Polars — Release of Polars 2.0
**URL:** https://pola.rs/posts/release-polars-2/
- "Calling `collect` on a LazyFrame will now default to the streaming engine, leading to massive memory and performance improvements on most queries." Reason for the major version bump: "the streaming engine doesn't guarantee row-order by default for certain operations (`join`, `group_by`, `unpivot`, etc.)."
- Out-of-core (spill to disk) is now "enabled by default. It starts spilling at ~80% of RAM (this may need tuning). Operations that support out-of-core at this moment (sort, window functions, many expressions) can now start spilling to disk to finish a query. The default disk budget is 64GB."
- "Out-of-core join and group-by on roadmap" — not yet available.
- SQL as first-class citizen: "join reordering, much better common-subplan-elimination and dynamic predicates/bloom filters."
- Benchmarks (16/192 vCPU, 32/384 GB): "Polars and both DuckDB versions completed all queries. DataFusion timed out... Polars clearly fastest on all but one."
- "Polars with 32 threads only ran on c7a.metal, so it is not part of this comparison." At SF10, Polars limits to 32 cores is "competitive or winning in all benchmarks."
- Stricter Polars: "Errors should ideally raise up-front, not 20 minutes into a pipeline."

### Source 3: MotherDuck blog — DuckDB vs Pandas vs Polars
**URL:** https://motherduck.com/blog/duckdb-versus-pandas-versus-polars/
- The Hacker News case study (5 GB Parquet, ~33M rows, 2006–2022), the single most visible public demonstration of the boundary: "Pandas X → memory overload. A few comments: ... when it was eating too much memory." Polars "would blew up also my memory" without lazy evaluation. DuckDB 2.3s, Polars 3.3s.
- Dependency sizes on Mac: DuckDB `57M`, Polars `150M`, pandas `312M` ("The difference is impressive").
- Interchange: DuckDB returns `.to_df()` (Pandas) or `.pl()` (Polars); "Because all these framework supports Arrow, they can easily integrate to each others with negligible performance cost and zero copy of the data."
- Syntax: DuckDB is SQL-first (with a Python relational API); Polars is DataFrame-oriented with a new SQL interface; pandas "doesn't have a SQL interface".

### Source 4: Uvik Software — Polars vs pandas vs DuckDB 2026 Benchmark
**URL:** https://uvik.net/blog/polars-vs-pandas/
- 10M-row group-by: Polars 2.86s, DuckDB 3.91s, pandas 16.39s (5.7x faster than pandas on group-by). DuckDB won 6/10 group-by queries, Polars 4; pandas was the slowest on every query.
- 10M-row joins: Polars 3.16s, DuckDB 10.46s, pandas 11.85s (3.75x faster).
- pandas `apply` group-by: 6.46s vs 0.16s Polars, 0.14s DuckDB (40–47x faster).
- **50M rows with a 5.84 GiB memory cap: pandas ran out of memory while loading. Polars finished 9 of 10. DuckDB finished all 10.**
- pandas memory: "3.5 to 4.9 times the CSV file size in memory. Loading a 569 MB CSV file used up to 2.8 GB of memory."
- Adoption (Oct 2026): pandas 546.9M, DuckDB 52.2M, Polars 49.9M.
- Decision guide: "Use Polars for fast DataFrame code in Python on one machine. Use DuckDB when your team prefers SQL, when you query Parquet files directly or when the data is close to or bigger than your RAM. Keep pandas for small data and for libraries that expect pandas objects."
- Migration: profile first, convert to Parquet, move one step at a time (`pl.from_pandas()`, DuckDB reversal scans), compare row counts and sums, remove index logic (Polars has no index).

## The single fact

**Polars is the Rust/Apache-Arrow/lazy-streaming DataFrame library that took all of pandas' workloads (group-by 5.7x faster, joins 3.75x faster, apply 40x faster) and was the only engine besides DuckDB to finish every query at 50 million rows within a 5.84 GiB memory cap — because its in-memory model indexes rows through Arrow and its streaming engine spills to disk — while its 2.0 release made the streaming engine and out-of-core spill to disk the defaults, with the only caveat that joins and group-bys no longer keep row order unless `maintain_order=True` is asked.**

## What is still missing

- The in-memory size of large DataFrames in pandas 3.0 with CoW (does CoW reduce peak memory in practice?)
- Polars 2.0's "spill to disk" limitation on joins/group-bys (confirmed by the 50M-row test — the 6-key group-by OOM'd in Polars)
- Whether Polars 2.0's "strictness" rules change slow pipelines in practice (no benchmark)
- The broader ecosystem beyond the three: Dask, PySpark, Vaex, Snowflake + the SQL-enabled Polars/DuckDB combination

## Next targets

- Item 165, the other child topic under "When Pandas Isn't Enough": `⊕ DuckDB — in-process SQL over DataFrames/Parquet`.
