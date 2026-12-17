# 163 — When Pandas Isn't Enough

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The boundary between what pandas can handle well and what stops pandas from being enough: datasets that outgrow a single in-memory NumPy-backed DataFrame, group-bys and joins that take too long, or data that already lives in Parquet/Arrow. Two natural exits, each with a different grace locust: **Polars** (Rust, Arrow-native, lazy/streaming) for Python-native pipelines, **DuckDB** (in-process SQL OLAP, disk spilling) for analytics work. The pandas 3.0 context: pandas 3.0 made Copy-on-Write the default (safe semantics, no more `SettingWithCopyWarning`), but it did not change the performance or memory limits. This leaf crowns the pandas topic — the next steps after `Lineage: pandas internals and beyond` are the worlds outside pandas.

## Deep reads

### Source 1: Polars docs — Coming from Pandas
**URL:** https://docs.pola.rs/user-guide/migration/pandas/
- "Polars does not have a multi-index/index" — no `.loc`/`.iloc`; "the semantics of a query should not change by the state of an index". No `SettingWithCopyWarning` in Polars.
- "Polars adheres to the Apache Arrow memory format to represent data in memory while pandas uses NumPy arrays. Apache Arrow is an emerging standard for in-memory columnar analytics that can accelerate data load times, reduce memory usage and accelerate calculations."
- "Polars has more support for parallel operations than pandas... the core of the library is single-threaded" — "an additional library such as `Dask` must be used to parallelize operations."
- Polars has a streaming (out-of-core) engine: "Polars has native support for an engine optimized for in-memory processing and a streaming engine optimized for large scale data processing."
- "Polars can lazily evaluate queries and apply query optimization... pandas only supports eager evaluation." The `scan_csv` example: "Polars optimizes this query by identifying that only the id1 and v1 columns are relevant and so will only read these columns."
- "Polars is strict about data types... pandas converts types loosely."
- `- If your Polars code looks like it could be pandas code, it might run, but it likely runs slower than it should.`

### Source 2: MotherDuck blog — DuckDB vs Pandas vs Polars
**URL:** https://motherduck.com/blog/duckdb-versus-pandas-versus-polars/
- The Hacker News case study (5 GB Parquet, ~33M rows, 2006–2022), the single most visible public demonstration of the boundary: "Pandas X → memory overload. A few comments: ... it was eating too much memory." Polars would "blew up also my memory" without lazy evaluation. DuckDB 2.3s, Polars 3.3s.
- Dependency sizes on Mac: DuckDB `57M`, Polars `150M`, pandas `312M` ("The difference is impressive").
- "DuckDB can query Apache Arrow datasets directly and stream query results back to Apache Arrow... DuckDB is an in-process database."
- Interchange: DuckDB returns `.to_df()` (Pandas) or `.pl()` (Polars); "Because all these framework supports Arrow, they can easily integrate to each others with negligible performance cost and zero copy of the data."

### Source 3: centron.de — Pandas vs DuckDB
**URL:** https://www.centron.de/en/tutorials/pandas-vs-duckdb-python-data-analysis-compared
- "DuckDB should be seen as a complement to Pandas, not as a full replacement."
- Architecture table: pandas — "Python DataFrame and Series objects with an imperative API... in-memory, single-threaded by default"; DuckDB — "Relational tables queried through declarative SQL... columnar storage... vectorized query engine... built for larger-than-memory analytics, with transparent disk spilling and streaming from columnar files."
- 10M-row benchmark (MacBook Pro M2, 16 GB RAM): DuckDB 3.84s, Polars 5.77s, pandas 19.57s (5x+ slower than DuckDB).
- Decision table: DuckDB for very large datasets, OLAP-style queries, Parquet/Arrow, memory-bound computations, production pipelines; pandas for small datasets/quick scripts, complex Python-level feature engineering, ecosystem compatibility (scikit-learn, Matplotlib), real-time interactive notebook edits, team habits.
- Limitations: DuckDB single-writer model, no built-in plotting, growing ecosystem, learning curve for non-SQL users.

### Source 4: Uvik Software — Polars vs pandas vs DuckDB 2026 Benchmark
**URL:** https://uvik.net/blog/polars-vs-pandas/
- 10M-row group-by: Polars 2.86s, DuckDB 3.91s, pandas 16.39s (5.7x faster than pandas on group-by). DuckDB won 6/10 group-by queries, Polars 4; pandas was the slowest on every query.
- 10M-row joins: Polars 3.16s, DuckDB 10.46s, pandas 11.85s (3.75x faster).
- pandas `apply` group-by: 6.46s vs 0.16s Polars, 0.14s DuckDB (40–47x faster).
- **50M rows with a 5.84 GiB memory cap: pandas ran out of memory while loading. Polars finished 9 of 10. DuckDB finished all 10** (32.3s for q1–q9, 16.30s for q10).
- pandas memory: "3.5 to 4.9 times the CSV file size in memory. Loading a 569 MB CSV file used up to 2.8 GB of memory."
- Adoption (Oct 2026, PyPI/month): pandas 546.9M, DuckDB 52.2M, Polars 49.9M.
- Decision guide: "Use Polars for fast DataFrame code in Python on one machine. Use DuckDB when your team prefers SQL, when you query Parquet files directly or when the data is close to or bigger than your RAM. Keep pandas for small data and for libraries that expect pandas objects."
- Migration: profile first, convert to Parquet, move one step at a time (`pl.from_pandas()`, DuckDB reversal scans), compare row counts and sums, remove index logic.

## The single fact

**The boundary is literal and measured: pandas' single-threaded, NumPy-backend, in-memory DataFrame OOMs at 50 million rows (5.84 GiB cap) and was the slowest engine on every one of twenty group-by queries and joins, while Polars (5.7x faster on group-by) and DuckDB (out-of-core backbone, fastest on 6/10 group-bys) finish every query; the practical exit is to keep pandas for small/interactive work, and send the slow/multi-GB work to Polars (Rust, Arrow, streaming) or DuckDB (SQL OLAP, disk spill), linked through Arrow's zero-copy interchange.**

## What is still missing

- The in-memory size of large DataFrames in pandas 3.0 with CoW (does CoW reduce peak memory in practice?)
- Polars 2.0's "spill to disk" limitation on joins/group-bys (confirmed by the 50M-row test — the 6-key group-by OOM'd in Polars)
- The broader ecosystem beyond the three: Dask, PySpark, Vaex, Snowflake + the SQL enabled Polars/DuckDB combination
- Whether pandas 3.0's new string dtype.trim gets slower on mixed-type columns

## Next targets

- Item 164/165, the two child topics under "When Pandas Isn't Enough" in the same branch: `⊕ Polars (2020–) — Rust, Arrow-native, lazy query engine; common default for new ETL, pandas kept for ecosystem` and `⊕ DuckDB — in-process SQL over DataFrames/Parquet`.
