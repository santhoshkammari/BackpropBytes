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

<figure class="dg">
<svg viewBox="0 0 440 244" role="img" aria-label="Left: a row engine runs the interpreted operation once per row, six times for six rows. Right: a vectorized engine runs one operation over a batch of six values."><title>Left: a row engine runs the interpreted operation once per row, six times for six rows. Right: a vectorized engine runs one operation over a batch of six values.</title><desc>Queries are still interpreted, but the cost is paid once per batch of values, not once per row.</desc>
<defs><marker id="d164a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d164b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="22" text-anchor="middle">Row at a time</text>
<text class="h" x="330" y="22" text-anchor="middle">Vector at a time</text>
<path class="gr" d="M220,10 V244"/>
<rect class="bx" x="30" y="38" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="54" text-anchor="middle">r1</text>
<path class="ln" d="M74,49 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="38" width="70" height="22" rx="3"/>
<text class="s" x="153" y="54" text-anchor="middle">op</text>
<rect class="bx" x="30" y="66" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="82" text-anchor="middle">r2</text>
<path class="ln" d="M74,77 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="66" width="70" height="22" rx="3"/>
<text class="s" x="153" y="82" text-anchor="middle">op</text>
<rect class="bx" x="30" y="94" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="110" text-anchor="middle">r3</text>
<path class="ln" d="M74,105 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="94" width="70" height="22" rx="3"/>
<text class="s" x="153" y="110" text-anchor="middle">op</text>
<rect class="bx" x="30" y="122" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="138" text-anchor="middle">r4</text>
<path class="ln" d="M74,133 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="122" width="70" height="22" rx="3"/>
<text class="s" x="153" y="138" text-anchor="middle">op</text>
<rect class="bx" x="30" y="150" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="166" text-anchor="middle">r5</text>
<path class="ln" d="M74,161 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="150" width="70" height="22" rx="3"/>
<text class="s" x="153" y="166" text-anchor="middle">op</text>
<rect class="bx" x="30" y="178" width="44" height="22" rx="0"/>
<text class="s m" x="52" y="194" text-anchor="middle">r6</text>
<path class="ln" d="M74,189 H116" marker-end="url(#d164a)"/>
<rect class="bxw" x="118" y="178" width="70" height="22" rx="3"/>
<text class="s" x="153" y="194" text-anchor="middle">op</text>
<rect class="bxa" x="250" y="38" width="44" height="28" rx="0"/>
<text class="s" x="272" y="57" text-anchor="middle">v1</text>
<rect class="bxa" x="250" y="66" width="44" height="28" rx="0"/>
<text class="s" x="272" y="85" text-anchor="middle">v2</text>
<rect class="bxa" x="250" y="94" width="44" height="28" rx="0"/>
<text class="s" x="272" y="113" text-anchor="middle">v3</text>
<rect class="bxa" x="250" y="122" width="44" height="28" rx="0"/>
<text class="s" x="272" y="141" text-anchor="middle">v4</text>
<rect class="bxa" x="250" y="150" width="44" height="28" rx="0"/>
<text class="s" x="272" y="169" text-anchor="middle">v5</text>
<rect class="bxa" x="250" y="178" width="44" height="28" rx="0"/>
<text class="s" x="272" y="197" text-anchor="middle">v6</text>
<path class="la" d="M294,122 H336" marker-end="url(#d164b)"/>
<rect class="bxo" x="338" y="104" width="84" height="36" rx="5"/>
<text x="380.0" y="126.9" text-anchor="middle">one op</text>
<text class="s wa" x="110" y="232" text-anchor="middle">overhead per row</text>
<text class="s ok" x="330" y="232" text-anchor="middle">overhead per vector</text>
</svg>
<figcaption>Queries are still interpreted, but the cost is paid once per batch of values, not once per row.</figcaption>
</figure>

- Feature-Rich: "extensive support for complex queries in SQL with a large function library, window functions, etc." and "transactional guarantees (ACID properties) through our custom, bulk-optimized Multi-Version Concurrency Control (MVCC)."
- Extensible: "many of DuckDB's key features, such as support for the Parquet file format, JSON, time zones, and support for the HTTP(S) and S3 protocols are implemented as extensions."

### Source 2: SQLServerCentral — Stop Using Pandas for Aggregations — Try DuckDB Instead
**URL:** https://www.sqlservercentral.com/blogs/stop-using-pandas-for-aggregations-try-duckdb-instead
- "If you've ever loaded a 2 GB CSV into pandas just to run a few aggregations — and watched your machine struggle — there's a better tool for the job."
- In-process: "Traditional databases run as a separate server process. Your application connects over a network socket, serializes the query, waits for the server to deserialize and execute it... DuckDB runs inside your process — no server, no network round-trip."

<figure class="dg">
<svg viewBox="0 0 440 252" role="img" aria-label="Top: an app sends a serialized query over a socket to a separate database server and gets results back. Bottom: DuckDB runs inside the Python process and reads a pandas DataFrame's data directly with no copy."><title>Top: an app sends a serialized query over a socket to a separate database server and gets results back. Bottom: DuckDB runs inside the Python process and reads a pandas DataFrame's data directly with no copy.</title><desc>A server database pays for a socket round trip; DuckDB lives in your process and reads your DataFrame in place.</desc>
<defs><marker id="d164c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d164d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Server database: two processes</text>
<rect class="bx" x="20" y="40" width="120" height="40" rx="5"/>
<text x="80.0" y="64.9" text-anchor="middle">your app</text>
<rect class="bx" x="300" y="40" width="120" height="40" rx="5"/>
<text x="360.0" y="64.9" text-anchor="middle">DB server</text>
<path class="ln" d="M140,52 H298" marker-end="url(#d164c)"/>
<text class="s m" x="220" y="46" text-anchor="middle">query, serialized</text>
<path class="ln" d="M300,68 H142" marker-end="url(#d164c)"/>
<text class="s m" x="220" y="86" text-anchor="middle">result back</text>
<text class="s wa" x="220" y="106" text-anchor="middle">over a network socket</text>
<path class="gr" d="M10,122 H430"/>
<text class="h" x="20" y="146">DuckDB: inside your process</text>
<rect class="bx dash" x="20" y="158" width="400" height="82" rx="6"/>
<text class="s m" x="32" y="176">Python process</text>
<rect class="bxa" x="40" y="186" width="130" height="38" rx="5"/>
<text x="105.0" y="209.9" text-anchor="middle">DuckDB</text>
<rect class="bxo" x="280" y="186" width="124" height="38" rx="5"/>
<text x="342.0" y="209.9" text-anchor="middle">pandas df</text>
<path class="la" d="M280,205 H172" marker-end="url(#d164d)"/>
<text class="s ac" x="225" y="198" text-anchor="middle">read, no copy</text>
</svg>
<figcaption>A server database pays for a socket round trip; DuckDB lives in your process and reads your DataFrame in place.</figcaption>
</figure>

- Zero-copy on pandas: "DuckDB can run queries directly on an existing pandas DataFrame without ever copying the data."
- Direct file queries: "One of DuckDB's most practical features is its ability to query files directly from the FROM clause. You can point it at a local Parquet file, a remote CSV over HTTPS, or even an S3 bucket — without defining a schema or creating a table first."
- Columnar execution: "Instead of processing one row at a time (like PostgreSQL or MySQL do internally for OLTP), DuckDB processes large batches of column values together in a single CPU operation... you can comfortably run GROUP BY queries over tens of millions of rows on a standard laptop in seconds."
- Workflows: ETL pre-processing, format conversion (`COPY ... TO`), ad-hoc analytics, privacy-first analysis.

<figure class="dg">
<svg viewBox="0 0 440 212" role="img" aria-label="Local Parquet, CSV over HTTPS and an S3 bucket flow into DuckDB SQL; results go to pandas with to_df, to Polars with pl, or to a new file with COPY TO."><title>Local Parquet, CSV over HTTPS and an S3 bucket flow into DuckDB SQL; results go to pandas with to_df, to Polars with pl, or to a new file with COPY TO.</title><desc>DuckDB reads files and URLs straight from the FROM clause and hands results to pandas, Polars or a file.</desc>
<defs><marker id="d164e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d164f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Query files right in FROM</text>
<rect class="bx" x="20" y="40" width="140" height="34" rx="5"/>
<text x="90.0" y="61.9" text-anchor="middle">local Parquet</text>
<path class="ln" d="M160,57 L198,86" marker-end="url(#d164e)"/>
<rect class="bx" x="20" y="90" width="140" height="34" rx="5"/>
<text x="90.0" y="111.9" text-anchor="middle">CSV over HTTPS</text>
<path class="ln" d="M160,107 L198,100" marker-end="url(#d164e)"/>
<rect class="bx" x="20" y="140" width="140" height="34" rx="5"/>
<text x="90.0" y="161.9" text-anchor="middle">S3 bucket</text>
<path class="ln" d="M160,157 L198,114" marker-end="url(#d164e)"/>
<rect class="bxa" x="200" y="72" width="90" height="56" rx="5"/>
<text x="245.0" y="95.9" text-anchor="middle">DuckDB</text>
<text x="245.0" y="113.9" text-anchor="middle">SQL</text>
<rect class="bxo" x="326" y="34" width="104" height="40" rx="5"/>
<text class="s" x="378.0" y="50.2" text-anchor="middle">pandas</text>
<text class="s" x="378.0" y="66.2" text-anchor="middle">.to_df()</text>
<path class="la" d="M290,86 L324,54" marker-end="url(#d164f)"/>
<rect class="bxo" x="326" y="84" width="104" height="40" rx="5"/>
<text class="s" x="378.0" y="100.2" text-anchor="middle">Polars</text>
<text class="s" x="378.0" y="116.2" text-anchor="middle">.pl()</text>
<path class="la" d="M290,100 L324,104" marker-end="url(#d164f)"/>
<rect class="bxo" x="326" y="134" width="104" height="40" rx="5"/>
<text class="s" x="378.0" y="150.2" text-anchor="middle">new file</text>
<text class="s" x="378.0" y="166.2" text-anchor="middle">COPY TO</text>
<path class="la" d="M290,114 L324,154" marker-end="url(#d164f)"/>
<text class="s m" x="20" y="200">no schema, no table first</text>
</svg>
<figcaption>DuckDB reads files and URLs straight from the FROM clause and hands results to pandas, Polars or a file.</figcaption>
</figure>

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
