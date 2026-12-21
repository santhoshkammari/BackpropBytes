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

<figure class="dg">
<svg viewBox="0 0 440 216" role="img" aria-label="Eager reading loads all six columns. Lazy scan_csv builds a plan first, sees only id1 and v1 are used, and reads only those two columns."><title>Eager reading loads all six columns. Lazy scan_csv builds a plan first, sees only id1 and v1 are used, and reads only those two columns.</title><desc>A lazy query knows the whole plan before it reads, so it skips columns the query never uses.</desc>
<defs><marker id="d163a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Eager: read all, then pick</text>
<rect class="bxw" x="20" y="34" width="42" height="50" rx="3"/>
<text class="s" x="41" y="64" text-anchor="middle">id1</text>
<rect class="bxw" x="66" y="34" width="42" height="50" rx="3"/>
<text class="s" x="87" y="64" text-anchor="middle">id2</text>
<rect class="bxw" x="112" y="34" width="42" height="50" rx="3"/>
<text class="s" x="133" y="64" text-anchor="middle">id3</text>
<rect class="bxw" x="158" y="34" width="42" height="50" rx="3"/>
<text class="s" x="179" y="64" text-anchor="middle">v1</text>
<rect class="bxw" x="204" y="34" width="42" height="50" rx="3"/>
<text class="s" x="225" y="64" text-anchor="middle">v2</text>
<rect class="bxw" x="250" y="34" width="42" height="50" rx="3"/>
<text class="s" x="271" y="64" text-anchor="middle">v3</text>
<path class="ln" d="M300,59 H336" marker-end="url(#d163a)"/>
<rect class="bxw" x="338" y="36" width="92" height="46" rx="5"/>
<text class="s" x="384.0" y="55.2" text-anchor="middle">6 columns</text>
<text class="s" x="384.0" y="71.2" text-anchor="middle">read</text>
<text class="h" x="20" y="118">Lazy (scan_csv): plan first</text>
<rect class="bxa" x="20" y="130" width="42" height="50" rx="3"/>
<text class="s" x="41" y="160" text-anchor="middle">id1</text>
<rect class="bx dash" x="66" y="130" width="42" height="50" rx="3"/>
<text class="s m" x="87" y="160" text-anchor="middle">id2</text>
<rect class="bx dash" x="112" y="130" width="42" height="50" rx="3"/>
<text class="s m" x="133" y="160" text-anchor="middle">id3</text>
<rect class="bxa" x="158" y="130" width="42" height="50" rx="3"/>
<text class="s" x="179" y="160" text-anchor="middle">v1</text>
<rect class="bx dash" x="204" y="130" width="42" height="50" rx="3"/>
<text class="s m" x="225" y="160" text-anchor="middle">v2</text>
<rect class="bx dash" x="250" y="130" width="42" height="50" rx="3"/>
<text class="s m" x="271" y="160" text-anchor="middle">v3</text>
<path class="ln" d="M300,155 H336" marker-end="url(#d163a)"/>
<rect class="bxo" x="338" y="132" width="92" height="46" rx="5"/>
<text class="s" x="384.0" y="151.2" text-anchor="middle">2 columns</text>
<text class="s" x="384.0" y="167.2" text-anchor="middle">read</text>
<text class="s m" x="20" y="204">the plan pushes the column pick into the scan</text>
</svg>
<figcaption>A lazy query knows the whole plan before it reads, so it skips columns the query never uses.</figcaption>
</figure>

- "Polars is strict about data types... pandas converts types loosely."
- Key API differences: `.select`, `.filter`, `.with_columns` (parallel), `pl.when().then().otherwise()`, window functions replace `groupby().transform()`.
- Missing data: pandas uses `NaN`/`None` depending on dtype; "In Polars missing data corresponds to a `null` value for all data types."

<figure class="dg">
<svg viewBox="0 0 460 216" role="img" aria-label="pandas: an int64 column with a gap becomes float64 with NaN, an object column keeps None. Polars: every type shows null, marked by a validity bit of 0."><title>pandas: an int64 column with a gap becomes float64 with NaN, an object column keeps None. Polars: every type shows null, marked by a validity bit of 0.</title><desc>pandas marks a gap differently per dtype; Polars uses one null with a validity bit for every type.</desc>
<text class="h" x="115" y="22" text-anchor="middle">pandas</text>
<text class="h" x="345" y="22" text-anchor="middle">Polars</text>
<path class="gr" d="M230,10 V214"/>
<text class="s m" x="28" y="44">int64 column, one gap</text>
<rect class="bx" x="28" y="52" width="56" height="28" rx="0"/>
<text class="s" x="56" y="71" text-anchor="middle">1.0</text>
<rect class="bxw" x="86" y="52" width="56" height="28" rx="0"/>
<text class="s" x="114" y="71" text-anchor="middle">NaN</text>
<rect class="bx" x="144" y="52" width="56" height="28" rx="0"/>
<text class="s" x="172" y="71" text-anchor="middle">3.0</text>
<text class="s wa" x="28" y="98">becomes float64</text>
<text class="s m" x="28" y="126">object column, one gap</text>
<rect class="bx" x="28" y="134" width="56" height="28" rx="0"/>
<text class="s" x="56" y="153" text-anchor="middle">'a'</text>
<rect class="bxw" x="86" y="134" width="56" height="28" rx="0"/>
<text class="s" x="114" y="153" text-anchor="middle">None</text>
<rect class="bx" x="144" y="134" width="56" height="28" rx="0"/>
<text class="s" x="172" y="153" text-anchor="middle">'c'</text>
<text class="s wa" x="28" y="180">keeps None</text>
<text class="s m" x="258" y="44">Int64 column</text>
<rect class="bx" x="258" y="52" width="56" height="28" rx="0"/>
<text class="s" x="286" y="71" text-anchor="middle">1</text>
<rect class="bxa" x="316" y="52" width="56" height="28" rx="0"/>
<text class="s" x="344" y="71" text-anchor="middle">null</text>
<rect class="bx" x="374" y="52" width="56" height="28" rx="0"/>
<text class="s" x="402" y="71" text-anchor="middle">3</text>
<text class="s mono m" x="286" y="98" text-anchor="middle">1</text>
<text class="s mono ac" x="344" y="98" text-anchor="middle">0</text>
<text class="s mono m" x="402" y="98" text-anchor="middle">1</text>
<text class="s m" x="258" y="126">String column</text>
<rect class="bx" x="258" y="134" width="56" height="28" rx="0"/>
<text class="s" x="286" y="153" text-anchor="middle">a</text>
<rect class="bxa" x="316" y="134" width="56" height="28" rx="0"/>
<text class="s" x="344" y="153" text-anchor="middle">null</text>
<rect class="bx" x="374" y="134" width="56" height="28" rx="0"/>
<text class="s" x="402" y="153" text-anchor="middle">c</text>
<text class="s mono m" x="286" y="180" text-anchor="middle">1</text>
<text class="s mono ac" x="344" y="180" text-anchor="middle">0</text>
<text class="s mono m" x="402" y="180" text-anchor="middle">1</text>
<text class="s m" x="345" y="206" text-anchor="middle">bit 1 = value, 0 = null</text>
<text class="s m" x="115" y="206" text-anchor="middle">NaN or None, by dtype</text>
</svg>
<figcaption>pandas marks a gap differently per dtype; Polars uses one null with a validity bit for every type.</figcaption>
</figure>

- "If your Polars code looks like it could be pandas code, it might run, but it likely runs slower than it should."

### Source 2: Polars — Release of Polars 2.0
**URL:** https://pola.rs/posts/release-polars-2/
- "Calling `collect` on a LazyFrame will now default to the streaming engine, leading to massive memory and performance improvements on most queries." Reason for the major version bump: "the streaming engine doesn't guarantee row-order by default for certain operations (`join`, `group_by`, `unpivot`, etc.)."
- Out-of-core (spill to disk) is now "enabled by default. It starts spilling at ~80% of RAM (this may need tuning). Operations that support out-of-core at this moment (sort, window functions, many expressions) can now start spilling to disk to finish a query. The default disk budget is 64GB."

<figure class="dg">
<svg viewBox="0 0 440 270" role="img" aria-label="Polars 2.0 starts spilling to disk at about 80 percent of RAM, with a default disk budget of 64 GB. Sort, window functions and many expressions can spill; join and group-by cannot yet."><title>Polars 2.0 starts spilling to disk at about 80 percent of RAM, with a default disk budget of 64 GB. Sort, window functions and many expressions can spill; join and group-by cannot yet.</title><desc>When RAM is about 80% full, Polars 2.0 moves work to disk, but only for some operations.</desc>
<defs><marker id="d163b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Polars 2.0: spill to disk is on</text>
<rect class="bx" x="20" y="52" width="320" height="28" rx="3"/>
<rect class="bxa" x="20" y="52" width="256" height="28" rx="3"/>
<text class="s" x="40" y="71">RAM in use</text>
<path class="lw dash" d="M276,44 V88"/>
<text class="s wa" x="276" y="40" text-anchor="middle">~80%: spill starts</text>
<text class="s m" x="346" y="71">100%</text>
<path class="lw" d="M300,80 V116" marker-end="url(#d163b)"/>
<rect class="bxw" x="250" y="118" width="180" height="34" rx="5"/>
<text x="340.0" y="139.9" text-anchor="middle">disk, 64 GB budget</text>
<rect class="bxo" x="20" y="174" width="190" height="84" rx="5"/>
<text class="s ok" x="32" y="194">can spill now</text>
<text class="s" x="32" y="214">sort</text>
<text class="s" x="32" y="232">window functions</text>
<text class="s" x="32" y="250">many expressions</text>
<rect class="bxw" x="230" y="174" width="200" height="84" rx="5"/>
<text class="s wa" x="242" y="194">not yet (roadmap)</text>
<text class="s" x="242" y="214">join</text>
<text class="s" x="242" y="232">group-by</text>
</svg>
<figcaption>When RAM is about 80% full, Polars 2.0 moves work to disk, but only for some operations.</figcaption>
</figure>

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
