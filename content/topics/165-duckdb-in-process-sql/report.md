# 165 — ⊕ DuckDB — in-process SQL over DataFrames/Parquet

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What DuckDB *is*: an in-process analytical SQL database system — SQLite-like (simple, embedded, no server) but built for analytical queries (OLAP), with a columnar-vectorized engine, MVCC transactions, and extension support for Parquet, JSON, HTTP(S)/S3. Where it fits in the "when pandas isn't enough" landscape: the workloads one pandas DataFrame cannot handle — aggregations over tens of millions of rows, joins on multi-gigabyte files, formats that already live as Parquet/CSV — all done with `duckdb.sql(...)` inside a running Python process. The parent leaf (164, Polars) covers Python-native pipelines; DuckDB covers SQL-native analytics. Together they close the question: pandas is the DataFrame default; Polars and DuckDB are the right tools when pandas' in-memory/NumPy/Python-native model becomes the bottleneck.

## Deep reads

### Source 1: DuckDB — Why DuckDB
**URL:** https://duckdb.org/why_duckdb.html
- "DuckDB is a relational (table-oriented) DBMS that supports the Structured Query Language (SQL). ... DuckDB adopted the ideas of simplicity and in-process operation — but later stepped out of the realm of in-process operations through the Quack protocol."
- "By default, DuckDB does not run as a separate process but is completely embedded within a host process. For the analytical use cases that DuckDB targets, this has the additional advantage of high-speed data transfer to and from the database. In some cases, DuckDB can process foreign data without copying. For example, the DuckDB Python package can run queries directly on Pandas data without ever importing or copying any data."
- "DuckDB is designed to support analytical query workloads, also known as online analytical processing (OLAP). These workloads are characterized by complex, relatively long-running queries that process significant portions of the stored dataset, for example aggregations over entire tables or joins between several large tables."
- "DuckDB uses a columnar-vectorized query execution engine, where queries are still interpreted, but a large batch of values (a 'vector') are processed in one operation. This greatly reduces overhead present in traditional systems such as PostgreSQL, MySQL or SQLite which process each row sequentially."
- Feature-Rich: "extensive support for complex queries in SQL with a large function library, window functions, etc." and "transactional guarantees (ACID properties) through our custom, bulk-optimized Multi-Version Concurrency Control (MVCC)."
- Extensible: "many of DuckDB's key features, such as support for the Parquet file format, JSON, time zones, and support for the HTTP(S) and S3 protocols are implemented as extensions."

### Source 2: SQLServerCentral — Stop Using Pandas for Aggregations — Try DuckDB Instead
**URL:** https://www.sqlservercentral.com/blogs/stop-using-pandas-for-aggregations-try-duckdb-instead
- "If you've ever loaded a 2 GB CSV into pandas just to run a few aggregations — and watched your machine struggle — there's a better tool for the job."
- In-process: "Traditional databases run as a separate server process. Your application connects over a network socket, serializes the query, waits for the server to deserialize and execute it... DuckDB runs inside your process — no server, no network round-trip."
- Zero-copy on pandas: "DuckDB can run queries directly on an existing pandas DataFrame without ever copying the data."
- Direct file queries: "One of DuckDB's most practical features is its ability to query files directly from the FROM clause. You can point it at a local Parquet file, a remote CSV over HTTPS, or even an S3 bucket — without defining a schema or creating a table first."
- Columnar execution: "Instead of processing one row at a time (like PostgreSQL or MySQL do internally for OLTP), DuckDB processes large batches of column values together in a single CPU operation... you can comfortably run GROUP BY queries over tens of millions of rows on a standard laptop in seconds."
- Workflows: ETL pre-processing, format conversion (`COPY ... TO`), ad-hoc analytics, privacy-first analysis.

### Source 3: Uvik Software — Polars vs pandas vs DuckDB 2026 Benchmark
**URL:** https://uvik.net/blog/polars-vs-pandas/
- DuckDB 1.5.6 ran 10 group-by queries on 10 million rows in 3.91s vs pandas 16.39s (4.2x faster); Polars 2.86s. DuckDB won 6 of 10 group-by queries, Polars 4; pandas slowest on every one.
- DuckDB joins: 10.46s (5 joins), behind Polars 3.16s but ahead of pandas 11.85s. "DuckDB writes each result to a new table... On a 128-core machine, the gap is smaller: DuckDB ran the 0.5 GB join set in 0.40 seconds and Polars in 0.30 seconds."
- **50M rows with a 5.84 GiB memory cap: pandas ran out of memory while loading. Polars finished 9 of 10. DuckDB finished all 10.**
- "DuckDB manages memory with a buffer manager and a memory limit (we set 4.6 GiB), and it can spill large operations to disk. It finished every query under the same cap."
- Adoption (Oct 2026): pandas 546.9M, DuckDB 52.2M, Polars 49.9M. Decision guide: "Use DuckDB when your team prefers SQL, when you query Parquet files directly or when the data is close to or bigger than your RAM."

### Source 4: MotherDuck — DuckDB vs Pandas vs Polars for Python Developers
**URL:** https://motherduck.com/blog/duckdb-versus-pandas-vs-polars/
- The Hacker News case study (5 GB Parquet, ~33M rows, 2006–2022): "Pandas X → memory overload." DuckDB 2.3s, Polars 3.3s. "Pandas wasn't able to get it through."
- "DuckDB is fast. It contains a columnar-vectorized query execution engine, where queries are still interpreted, but a large batch of values (a 'vector') are processed in one operation."
- Dependency sizes on Mac: DuckDB `57M`, Polars `150M`, pandas `312M`.
- Interchange: DuckDB `.to_df()` (Pandas), `.pl()` (Polars); "Because all these framework supports Arrow, they can easily integrate to each others with negligible performance cost and zero copy of the data."

## The single fact

**DuckDB is the in-process SQL OLAP engine that replaces pandas for aggregations and file queries: a 2 GB CSV group-by, a 5 GB Parquet file with 33M rows, or direct queries over Parquet/CSV/JSON/HTTP/S3 — all inside the Python process without server setup or data copies — with a columnar-vectorized engine that finished every 50M-row query under a 5.84 GiB cap while pandas ran out of memory.**

## What is still missing

- DuckDB's actual OOM thresholds vs Polars' spill-to-disk (the buffer-manager vs the spill engine, each with different limits)
- The "single-writer" limitation on persistent DuckDB files (not covered in the standalone sites)
- Whether DuckDB 2.0's SQL coverage has materialized benchmarks (the benchmark is 1.5.6)
- Large-file join best practices (DuckDB writes result tables; Polars is faster on joins)

## Next targets

- Item 166+ (the next leaf after DuckDB in the `Lineage: pandas internals and beyond` group), or the next unattempted group in the tree.
