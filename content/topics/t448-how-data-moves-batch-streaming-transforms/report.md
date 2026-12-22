# 448 — How data moves: batch, streaming, transforms

**Part:** MLOps · Data Foundations
**Status:** done
**Primary long read:** `content/book/ch15/02-data-infrastructure.md` (How Data Moves; Feature computation)
**Method:** read the primary docs of each engine (Kafka, Spark, Flink, dbt, Delta, Iceberg, Parquet) plus the papers behind the ideas (Dataflow, RDD, Spark SQL, Lambda/Kappa), then write what survives cross-checking.

## The one idea

Every data pipeline is the same three verbs: **read**, **transform**, **write**. What changes between systems is *when* the verbs run and *how much* input they see at once.

- **Batch**: read a bounded chunk (a day of files, a table), transform it, write it, stop. Cheap, replayable, easy to debug, hours stale.
- **Streaming**: read an unbounded sequence forever, transform each event as it arrives, write updates continuously. Always on, seconds fresh, much harder to get right.

The Dataflow paper makes the point that "batch" and "streaming" are really properties of the *execution engine*, not the data: the honest distinction is **bounded vs unbounded** input. A stream engine can process a bounded file, and a batch engine can chew through a stream in repeated runs. Keeping that vocabulary straight stops a lot of confused architecture debates. ([The Dataflow Model, VLDB 2015](https://vldb.org/pvldb/vol8/p1792-Akidau.pdf))

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Top: a batch job reads a bounded set of daily files, transforms them, writes one table and stops. Bottom: a stream is an endless sequence of events on a timeline; a watermark marks how far event time has progressed, a window closes when the watermark passes its end, and an event arriving behind the watermark is late.">
<defs><marker id="r448a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Batch: bounded input</text>
<rect class="bx" x="16" y="34" width="66" height="26" rx="3"/><text class="s" x="49" y="51" text-anchor="middle">day 1</text>
<rect class="bx" x="88" y="34" width="66" height="26" rx="3"/><text class="s" x="121" y="51" text-anchor="middle">day 2</text>
<rect class="bx" x="160" y="34" width="66" height="26" rx="3"/><text class="s" x="193" y="51" text-anchor="middle">day 3</text>
<path class="ln" d="M230,47 H262" marker-end="url(#r448a)"/>
<rect class="bxa" x="266" y="34" width="76" height="26" rx="3"/><text class="s" x="304" y="51" text-anchor="middle">job</text>
<path class="ln" d="M342,47 H374" marker-end="url(#r448a)"/>
<rect class="bxo" x="378" y="34" width="86" height="26" rx="3"/><text class="s" x="421" y="51" text-anchor="middle">one table</text>
<text class="s m" x="16" y="80">start and end known: process, write, stop, rerun</text>
<line class="gr" x1="16" y1="96" x2="464" y2="96"/>
<text class="h" x="16" y="120">Stream: unbounded input</text>
<path class="ln" d="M20,160 H452" marker-end="url(#r448a)"/>
<circle class="fa" cx="60" cy="160" r="4"/><circle class="fa" cx="110" cy="160" r="4"/><circle class="fa" cx="170" cy="160" r="4"/><circle class="fa" cx="250" cy="160" r="4"/><circle class="fa" cx="300" cy="160" r="4"/><circle class="fa" cx="360" cy="160" r="4"/><circle class="fa" cx="420" cy="160" r="4"/>
<text class="s m" x="60" y="180" text-anchor="middle">12:01</text>
<text class="s m" x="170" y="180" text-anchor="middle">12:04</text>
<text class="s m" x="300" y="180" text-anchor="middle">12:07</text>
<text class="s m" x="420" y="180" text-anchor="middle">12:10</text>
<path class="la dash" d="M316,126 V200"/>
<text class="s ac" x="322" y="138">watermark</text>
<path class="gr" d="M170,192 H316 M170,192 V200 M316,192 V200"/>
<text class="s" x="243" y="214" text-anchor="middle">window 12:04–12:07 closes</text>
<circle class="fw" cx="256" cy="160" r="4"/>
<text class="s wa" x="256" y="146" text-anchor="middle">late</text>
<text class="s m" x="16" y="240">late event: arrives behind the watermark, so its window may already be closed</text>
</svg>
<figcaption>A batch job owns a finite range and can rerun it; a stream never ends, so windows and watermarks decide when a result is final.</figcaption>
</figure>

## Bounded, unbounded, and the two architectures

**Lambda architecture** (Nathan Marz) runs two pipelines over the same immutable log: a slow **batch layer** that recomputes the complete, correct answer, and a fast **speed layer** that produces best-effort approximations; a **serving layer** merges them for queries. It works, but you write the same transformation twice, in two engines, and keep them in sync forever.

**Kappa architecture** (Jay Kreps, 2014) answers: just make the stream engine do both. Keep the full log (Kafka with long retention), and when code changes, replay history through the new version of the same streaming job into a new output table, then cut over. One code base, one engine. Kreps' own summary is that the real advantage "isn't about efficiency at all, but rather about allowing people to develop, test, debug, and operate their systems on top of a single processing framework." ([Questioning the Lambda Architecture](https://www.oreilly.com/radar/questioning-the-lambda-architecture/))

Neither is a law. Lambda still wins when the batch and real-time algorithms are genuinely different (a heavy model in batch, an approximation online), or when the batch path must stay the source of truth. Kappa wins when the same logic can run on a replay.

## ETL and ELT

Both patterns are extract → transform → load with two steps swapped:

| | ETL | ELT |
|---|---|---|
| Order | extract → **transform** → load | extract → load → **transform** |
| Where transform runs | a staging engine or ETL server | inside the warehouse or lakehouse |
| Destination sees | clean, modelled data | raw data, then modelled tables |
| Best when | destination compute is weak or expensive; PII must be masked before landing | warehouse compute is elastic; you want to keep raw data and re-derive later |

Historically ETL existed because on-prem warehouses had little spare compute and storage was expensive, so you only loaded what you needed. Cloud warehouses separated storage from compute, which made it practical to land everything raw and transform with SQL afterwards. That shift is what created the "analytics engineer" role and tools like dbt. ([IBM](https://www.ibm.com/think/topics/elt-vs-etl), [Google Cloud](https://cloud.google.com/discover/what-is-elt), [AWS](https://aws.amazon.com/compare/the-difference-between-etl-and-elt/))

The practical trade-off: ELT keeps raw history (so you can rebuild any model), but raw data with PII lands in the warehouse and must be governed there. ETL can strip or mask sensitive fields before they ever land, at the cost of losing the ability to re-derive something you did not extract.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left: ETL moves data from source through a transform step and then into the warehouse. Right: ELT loads raw data into the warehouse first and transforms it there with SQL. Below: the two orders and what each is good for.">
<defs><marker id="r448b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">ETL</text>
<text class="h" x="250" y="22">ELT</text>
<line class="gr" x1="238" y1="10" x2="238" y2="244"/>
<rect class="bx" x="14" y="40" width="58" height="28" rx="3"/><text class="s" x="43" y="58" text-anchor="middle">source</text>
<path class="ln" d="M72,54 H86" marker-end="url(#r448b)"/>
<rect class="bxa" x="90" y="40" width="66" height="28" rx="3"/><text class="s" x="123" y="58" text-anchor="middle">transform</text>
<path class="ln" d="M156,54 H170" marker-end="url(#r448b)"/>
<rect class="bxo" x="174" y="40" width="56" height="28" rx="3"/><text class="s" x="202" y="58" text-anchor="middle">warehouse</text>
<text class="s m" x="14" y="88">clean before it lands</text>
<text class="s m" x="14" y="106">staging engine pays</text>
<text class="s m" x="14" y="124">PII can be dropped early</text>
<rect class="bx" x="250" y="40" width="58" height="28" rx="3"/><text class="s" x="279" y="58" text-anchor="middle">source</text>
<path class="ln" d="M308,54 H322" marker-end="url(#r448b)"/>
<rect class="bxa" x="326" y="28" width="138" height="66" rx="4"/>
<text class="s" x="395" y="44" text-anchor="middle">warehouse</text>
<rect class="bx" x="334" y="54" width="48" height="26" rx="3"/><text class="s" x="358" y="71" text-anchor="middle">raw</text>
<path class="ln" d="M382,67 H396" marker-end="url(#r448b)"/>
<rect class="bxo" x="400" y="54" width="56" height="26" rx="3"/><text class="s" x="428" y="71" text-anchor="middle">SQL</text>
<text class="s m" x="250" y="112">raw kept, transform after</text>
<text class="s m" x="250" y="130">warehouse compute scales</text>
<text class="s m" x="250" y="148">rebuild any model later</text>
<rect class="bx" x="14" y="170" width="452" height="60" rx="4"/>
<text class="s" x="26" y="192">same three steps, different order:</text>
<text class="s mono" x="26" y="212">ETL: extract → transform → load</text>
<text class="s mono" x="26" y="228">ELT: extract → load → transform</text>
</svg>
<figcaption>ELT moves the transform into the warehouse, which is why dbt-style SQL modelling became the default on cloud warehouses.</figcaption>
</figure>

## Batch pipelines

A batch pipeline is a scheduled job over a bounded input. The core engineering problems:

1. **Idempotency.** A partition that is half-written and then retried must not double-count. The safe pattern is write-to-temp then atomic swap, or overwrite-by-partition (`INSERT OVERWRITE partition(dt='2024-01-05')`), or a merge on a deterministic key. If a rerun of the same date changes the answer, the pipeline is broken.
2. **Incremental vs full rebuild.** Full rebuild is simple and always correct; it gets slow. Incremental only processes new data, but must handle late-arriving rows, updates, and deletes (which is why table formats with merges exist).
3. **Backfills.** New feature or fixed bug → rerun history. Backfills must be chunked by date, parallelised, and isolated from the daily job (separate compute pool) so they do not clobber fresh data.
4. **File layout.** Columnar formats such as Parquet store data by column in row groups, with per-column statistics in the footer. That is what makes a query read 2 columns out of 200 and skip row groups whose min/max cannot match the filter. Many small files kill a batch job; compaction is part of the job.
5. **Layers.** The common bronze/silver/gold (raw → cleaned → business marts) split keeps raw immutable, so any downstream error can be rebuilt from bronze.

## Spark and PySpark

Spark's model, from the original RDD paper: an **RDD** is an immutable, partitioned dataset with a **lineage** (the transformations that made it). `map` and `filter` are **narrow** transformations (one input partition feeds one output partition); `groupByKey`, `join` and `repartition` are **wide** (output partitions need data from many input partitions), which forces a **shuffle**. ([RDD paper, NSDI 2012](https://www.usenix.org/system/files/conference/nsdi12/nsdi12-final138.pdf), [RDD Programming Guide](https://spark.apache.org/docs/latest/rdd-programming-guide))

Two consequences drive everything:

- **Laziness.** Transformations only build a plan. An **action** (`count`, `collect`, `write`) triggers execution. The driver turns lineage into a DAG of **stages**, cut at every shuffle, then one **task** per partition per stage. ([DAGScheduler](https://books.japila.pl/apache-spark-internals/scheduler/DAGScheduler/))
- **The shuffle is the cost.** It writes intermediate data to disk, serializes it, and moves it across the network. Most Spark tuning is really shuffle tuning: fewer/finer partitions, broadcast the small side of a join, avoid `groupByKey`, pre-aggregate.

`DataFrame`/SQL adds a second layer on top of RDDs. **Catalyst** turns your query into a tree and rewrites it (resolve names → rule-based optimizations such as predicate pushdown and column pruning → choose physical operators → generate code). **Tungsten** stores rows as compact binary `UnsafeRow`s and fuses a chain of operators into one generated Java method (**whole-stage codegen**). ([Spark SQL paper](https://people.csail.mit.edu/matei/papers/2015/sigmod_spark_sql.pdf), [Databricks: Deep Dive into Catalyst](https://www.databricks.com/blog/2015/04/13/deep-dive-into-spark-sqls-catalyst-optimizer.html))

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="A Spark action triggers one job. The plan is cut into stages at every shuffle: stage one reads and filters, a shuffle writes and reads data across the network, stage two groups and joins, another shuffle, stage three writes. Narrow operations are pipelined inside a stage; each stage runs one task per partition.">
<defs><marker id="r448d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r448e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">One action = one job, cut into stages</text>
<rect class="bxa" x="24" y="34" width="160" height="26" rx="3"/><text class="s" x="104" y="51" text-anchor="middle">read parquet</text>
<rect class="bx" x="24" y="68" width="160" height="26" rx="3"/><text class="s" x="104" y="85" text-anchor="middle">filter, select (narrow)</text>
<path class="lw" d="M104,94 V120" marker-end="url(#r448e)"/>
<text class="s wa" x="114" y="111">shuffle: write, then read</text>
<rect class="bx" x="24" y="124" width="160" height="26" rx="3"/><text class="s" x="104" y="141" text-anchor="middle">groupBy / join (wide)</text>
<path class="lw" d="M104,150 V176" marker-end="url(#r448e)"/>
<text class="s wa" x="114" y="167">shuffle again</text>
<rect class="bxo" x="24" y="180" width="160" height="26" rx="3"/><text class="s" x="104" y="197" text-anchor="middle">write table</text>
<path class="gr" d="M206,34 V94"/><text class="s m" x="214" y="68">stage 1</text>
<path class="gr" d="M206,124 V150"/><text class="s m" x="214" y="141">stage 2</text>
<path class="gr" d="M206,180 V206"/><text class="s m" x="214" y="197">stage 3</text>
<text class="s m" x="284" y="52">narrow: pipelined,</text>
<text class="s m" x="284" y="68">no data movement</text>
<text class="s m" x="284" y="128">wide: all-to-all,</text>
<text class="s m" x="284" y="144">disk + network</text>
<text class="s" x="284" y="188">each stage runs</text>
<text class="s" x="284" y="204">one task per partition</text>
</svg>
<figcaption>A shuffle is a barrier: the next stage cannot start until the previous stage's map output is complete.</figcaption>
</figure>

PySpark specifics that matter in practice:

- The Python driver builds the plan, but code runs in the JVM; only Python **UDFs** run in Python worker processes. A plain Python UDF pays pickle in and out per row and blocks whole-stage codegen. **Pandas UDFs** use Apache Arrow to move columnar batches and run vectorized pandas/NumPy code, which is typically far faster. ([Arrow in PySpark](https://spark.apache.org/docs/latest/api/python/tutorial/sql/arrow_pandas.html))
- `spark.sql.shuffle.partitions` defaults to **200**; with Adaptive Query Execution (default since Spark 3.2) Spark coalesces small shuffle partitions to about 64 MB and splits skewed ones. ([Performance Tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html))
- Broadcast join threshold is **10 MB** by default; broadcasting the small side removes the shuffle entirely.
- Skew is the classic silent killer: one hot key (`user_id = null`, a bot account) makes one task carry most of the data while the rest finish early. Fix with broadcast, hot-key isolation, salting, or let AQE split skewed sort-merge join partitions (a partition counts as skewed at 5× the median and over 256 MB).
- Cache only when a DataFrame is reused across actions; otherwise it wastes memory.

## Streaming pipelines

Streaming adds four hard problems on top of batch:

1. **Time.** **Event time** is when the event happened; **processing time** is when the operator sees it. They drift apart under load, retries and network delay. Event-time windows give deterministic, replayable results; processing-time windows are simpler but give different answers every run. ([Flink: Timely Stream Processing](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/))
2. **Completeness.** You never know if all events have arrived. A **watermark** `t` is a promise (often heuristic) that no event with timestamp ≤ t will arrive again. It lets windows close and state be freed. Late events after the watermark are dropped, or accepted within **allowed lateness**.
3. **State.** Aggregations, joins and dedup keep state that can grow without bound. Flink checkpoints that state with asynchronous barrier snapshotting (a Chandy–Lamport variant) into durable storage; recovery rewinds sources to the checkpoint and restores state. ([Flink: Stateful Stream Processing](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/stateful-stream-processing/))
4. **Guarantees.** *At-most-once* (may lose), *at-least-once* (may duplicate), *exactly-once* (each event affects state once). Exactly-once is never a property of the engine alone: it requires a **replayable source** and a **transactional or idempotent sink**. Flink says this explicitly, and so does Spark. ([Flink: Fault Tolerance](https://nightlies.apache.org/flink/flink-docs-stable/docs/learn-flink/fault_tolerance/), [Structured Streaming](https://spark.apache.org/docs/latest/streaming/))

Windows are the main tool for turning a stream into finite groups: **tumbling** (fixed, non-overlapping), **hopping/sliding** (fixed size, overlapping, a new one every slide), **session** (dynamic, closed by a gap of inactivity), and **cumulative** (grows within a step). Flink SQL exposes them as table-valued functions `TUMBLE`, `HOP`, `CUMULATE`, `SESSION`. ([Flink: Windowing TVF](https://nightlies.apache.org/flink/flink-docs-stable/docs/sql/reference/queries/window-tvf/))

## Kafka and event streaming

Kafka is a **distributed, partitioned, replicated commit log**, not a queue that deletes on read.

- A **topic** is split into **partitions**. Each partition is an append-only ordered log; every record gets a sequential **offset**.
- Ordering is guaranteed **only within a partition**. Partition by key (`user_id`) when per-key order matters.
- Records stay for a **retention** period (default 7 days, `retention.ms = 604800000`) or until a size limit, whether or not anyone read them. Consumers can therefore replay, or reset to an old offset. Some topics use **log compaction** instead: keep the last value per key (with tombstones for deletes) so a consumer can rebuild state. ([Kafka Introduction](https://kafka.apache.org/20/getting-started/introduction/), [Topic configs](https://kafka.apache.org/43/generated/topic_config.html))
- A **consumer group** has each partition assigned to exactly one consumer at a time; different groups each get the full stream. That is the unit of parallelism and of scaling.
- The consumer tracks its position by committing **offsets** to `__consumer_offsets`. It can only read up to the **high watermark**, the last offset replicated to all in-sync replicas.

Delivery semantics in Kafka: by default **at-least-once**. The **idempotent producer** (since 0.11, and the default since Kafka 3.0) removes duplicates from retries using a producer id plus sequence number; **transactions** make writes across partitions and the offset commit atomic, which is what Kafka Streams' `exactly_once_v2` uses. Transactions only cover Kafka-to-Kafka: writing to an external database can still duplicate, so the sink must be idempotent. ([Kafka delivery semantics](https://docs.confluent.io/kafka/design/delivery-semantics.html))

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A topic with three partitions, each an ordered log of records with offsets. Old segments left of the retention line are deleted. Consumer group A has two members, one owning partitions zero and one, the other owning partition two. Group B has a single member reading all three. Each group tracks its own committed offsets.">
<defs><marker id="r448f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">Topic: orders (3 partitions)</text>
<text class="s m" x="80" y="38">each cell is a record, in offset order</text>
<rect class="bx dash" x="80" y="48" width="34" height="24"/><text class="s m" x="97" y="64" text-anchor="middle">0</text>
<rect class="bx dash" x="114" y="48" width="34" height="24"/><text class="s m" x="131" y="64" text-anchor="middle">1</text>
<rect class="bxo" x="148" y="48" width="34" height="24"/><text class="s" x="165" y="64" text-anchor="middle">2</text>
<rect class="bx" x="182" y="48" width="34" height="24"/><text class="s" x="199" y="64" text-anchor="middle">3</text>
<rect class="bx" x="216" y="48" width="34" height="24"/><text class="s" x="233" y="64" text-anchor="middle">4</text>
<rect class="bx" x="250" y="48" width="34" height="24"/><text class="s" x="267" y="64" text-anchor="middle">5</text>
<rect class="bx" x="284" y="48" width="34" height="24"/><text class="s" x="301" y="64" text-anchor="middle">6</text>
<text class="s m" x="16" y="64">P0</text>
<rect class="bx dash" x="80" y="82" width="34" height="24"/><text class="s m" x="97" y="98" text-anchor="middle">0</text>
<rect class="bx dash" x="114" y="82" width="34" height="24"/><text class="s m" x="131" y="98" text-anchor="middle">1</text>
<rect class="bx" x="148" y="82" width="34" height="24"/><text class="s" x="165" y="98" text-anchor="middle">2</text>
<rect class="bxo" x="182" y="82" width="34" height="24"/><text class="s" x="199" y="98" text-anchor="middle">3</text>
<rect class="bx" x="216" y="82" width="34" height="24"/><text class="s" x="233" y="98" text-anchor="middle">4</text>
<rect class="bx" x="250" y="82" width="34" height="24"/><text class="s" x="267" y="98" text-anchor="middle">5</text>
<rect class="bx" x="284" y="82" width="34" height="24"/><text class="s" x="301" y="98" text-anchor="middle">6</text>
<text class="s m" x="16" y="98">P1</text>
<rect class="bx dash" x="80" y="116" width="34" height="24"/><text class="s m" x="97" y="132" text-anchor="middle">0</text>
<rect class="bx" x="114" y="116" width="34" height="24"/><text class="s" x="131" y="132" text-anchor="middle">1</text>
<rect class="bx" x="148" y="116" width="34" height="24"/><text class="s" x="165" y="132" text-anchor="middle">2</text>
<rect class="bx" x="182" y="116" width="34" height="24"/><text class="s" x="199" y="132" text-anchor="middle">3</text>
<rect class="bxo" x="216" y="116" width="34" height="24"/><text class="s" x="233" y="132" text-anchor="middle">4</text>
<rect class="bx" x="250" y="116" width="34" height="24"/><text class="s" x="267" y="132" text-anchor="middle">5</text>
<rect class="bx" x="284" y="116" width="34" height="24"/><text class="s" x="301" y="132" text-anchor="middle">6</text>
<text class="s m" x="16" y="132">P2</text>
<path class="lw dash" d="M140,40 V150"/>
<text class="s wa" x="140" y="162" text-anchor="middle">retention line:</text>
<text class="s wa" x="140" y="178" text-anchor="middle">older segments delete</text>
<text class="s ok" x="360" y="70">committed offset</text>
<text class="s ok" x="360" y="86">(green cell)</text>
<line class="gr" x1="16" y1="194" x2="464" y2="194"/>
<rect class="bxa" x="16" y="208" width="210" height="70" rx="4"/>
<text class="s" x="28" y="228">group A</text>
<text class="s mono" x="28" y="248">A1 → P0, P1</text>
<text class="s mono" x="28" y="266">A2 → P2</text>
<rect class="bxa" x="240" y="208" width="224" height="70" rx="4"/>
<text class="s" x="252" y="228">group B</text>
<text class="s mono" x="252" y="248">B1 → P0, P1, P2</text>
<text class="s m" x="252" y="266">own offsets, full stream</text>
</svg>
<figcaption>One partition goes to one consumer per group; different groups each read the whole topic. Old records vanish on retention, not on read.</figcaption>
</figure>

The Kafka ecosystem splits into layers: **Kafka Connect** for source/sink connectors (offsets stored in Kafka, so a dead worker resumes elsewhere), **Debezium** as CDC source connectors that turn a database's binlog/WAL into per-table change topics, **Kafka Streams / ksqlDB** for stateful processing inside Kafka (state stores, windowed aggregations, `exactly_once_v2`), and **Flink** for heavier event-time computation and joins downstream. ([Debezium](https://debezium.io/documentation/reference/stable/index.html), [Kafka Streams DSL](https://docs.confluent.io/platform/current/streams/developer-guide/dsl-api.html))

Change data capture deserves its own line: instead of polling `SELECT * WHERE updated_at > …` (misses deletes, races with updates), a log-based CDC connector reads the database's transaction log and emits every insert/update/delete as an event. The initial snapshot plus the log position gives a consistent history.

## dbt for SQL transformations

dbt is the ELT transform layer: each model is a `.sql` file containing one `SELECT`, and `{{ ref('other_model') }}` does two things at once: it resolves to the right table name for the environment, and it records a dependency edge. All refs together form the **DAG**, and `dbt run` builds nodes in dependency order. ([dbt: SQL models](https://docs.getdbt.com/docs/build/sql-models), [ref](https://docs.getdbt.com/reference/dbt-jinja-functions/ref))

The **materialization** decides what actually gets created:

| Materialization | What it does | Use when |
|---|---|---|
| `view` (default) | `create view as` | light transforms; always fresh |
| `table` | `create table as`, rebuilt each run | queried often; expensive logic |
| `incremental` | insert/merge only new rows | huge event tables, after the full build hurts |
| `ephemeral` | CTE, never created | small reusable intermediate logic |
| `materialized_view` | warehouse-managed refresh | want incremental-like freshness without dbt managing it |

`incremental` is where most bugs live: it needs a unique key, a strategy (`append`, `merge`, `delete+insert`), and a decision about late-arriving rows. A common failure is filtering on `updated_at > max(loaded_at)` and silently dropping events that arrive with an older timestamp. dbt tests (`unique`, `not_null`, `accepted_values`, `relationships`, plus singular SQL assertions) and source freshness checks are the guard rails; a test is just a query that returns failing rows. ([dbt: materializations](https://docs.getdbt.com/docs/build/materializations), [dbt: data tests](https://docs.getdbt.com/docs/build/data-tests))

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A dbt DAG: two raw sources feed staging models, staging joins into an intermediate model, which builds a fact table; a dimension comes from the user staging model. The fact and dimension feed a dashboard. Each node is labelled with its materialization: views for staging, ephemeral for intermediate, table or incremental for marts.">
<defs><marker id="r448g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">dbt DAG: ref() wires it, materialization stores it</text>
<rect class="bx" x="16" y="38" width="96" height="26" rx="3"/><text class="s" x="64" y="55" text-anchor="middle">raw_orders</text>
<rect class="bx" x="150" y="38" width="96" height="26" rx="3"/><text class="s" x="198" y="55" text-anchor="middle">raw_users</text>
<path class="ln" d="M64,64 V84" marker-end="url(#r448g)"/>
<path class="ln" d="M198,64 V84" marker-end="url(#r448g)"/>
<rect class="bxa" x="16" y="88" width="96" height="26" rx="3"/><text class="s" x="64" y="105" text-anchor="middle">stg_orders</text>
<rect class="bxa" x="150" y="88" width="96" height="26" rx="3"/><text class="s" x="198" y="105" text-anchor="middle">stg_users</text>
<text class="s m" x="16" y="128">view</text>
<text class="s m" x="150" y="128">view</text>
<path class="ln" d="M64,114 V136 H150 V152" marker-end="url(#r448g)"/>
<path class="ln" d="M198,114 V152" marker-end="url(#r448g)"/>
<rect class="bxa" x="96" y="156" width="120" height="26" rx="3"/><text class="s" x="156" y="173" text-anchor="middle">int_orders_joined</text>
<text class="s m" x="96" y="196">ephemeral (CTE)</text>
<path class="ln" d="M156,182 V202" marker-end="url(#r448g)"/>
<rect class="bxo" x="96" y="206" width="120" height="26" rx="3"/><text class="s" x="156" y="223" text-anchor="middle">fct_orders</text>
<text class="s m" x="96" y="246">incremental</text>
<path class="ln" d="M198,105 H300 V152" marker-end="url(#r448g)"/>
<rect class="bxo" x="252" y="156" width="96" height="26" rx="3"/><text class="s" x="300" y="173" text-anchor="middle">dim_users</text>
<text class="s m" x="252" y="196">table</text>
<path class="ln" d="M216,219 H330 V206" marker-end="url(#r448g)"/>
<path class="ln" d="M300,182 V206" marker-end="url(#r448g)"/>
<rect class="bxa" x="336" y="180" width="128" height="26" rx="3"/><text class="s" x="400" y="197" text-anchor="middle">dashboard</text>
</svg>
<figcaption>dbt turns a folder of SELECT statements into an ordered graph; each node's materialization is a separate storage decision.</figcaption>
</figure>

## Feature computation

A feature is a number computed from history at a point in time ("orders in the last 7 days as of this event"). Two contexts need it:

- **Offline / training**: over the full warehouse history, for every label timestamp. Must be **point-in-time correct** (as-of join): for a churned user on Jan 15, use features as they were on Jan 14, never later rows. Otherwise you leak the future and offline AUC lies.
- **Online / serving**: for one entity right now, in single-digit milliseconds, from a key-value store such as Redis or DynamoDB.

The same feature has two implementations by nature: a batch aggregation in Spark and a streaming aggregation in Flink/Spark Streaming. They drift. Typical causes: different window definitions (calendar 30 days vs rolling 720 hours), different time zones, different handling of nulls and late events, different code paths. That is **training-serving skew**; it fails quietly, because offline metrics stay fine while production degrades.

The defenses:

1. **One definition, two stores.** A declarative feature definition generates both the batch backfill and the streaming job; the offline store keeps history, the online store keeps the latest value.
2. **Backfill from the log/archive**, not by waiting for the stream to accumulate. A new feature needs a year of history on day one.
3. **Replay determinism.** Use event time and watermarks so a replay produces the same values as live processing, and make writes idempotent upserts keyed by entity + window.
4. **Parity checks.** Log the served feature vector with a timestamp, join it back to offline values, alert on mismatch; also compare distributions.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="The same seven-day feature is computed two ways: a batch job over the event archive writes full history to the offline store, which feeds a point-in-time join for training. A streaming job over Kafka writes the latest value to the online store for serving. A parity check joins logged served values back to offline values and alerts on mismatch.">
<defs><marker id="r448h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r448i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">One feature, two paths</text>
<rect class="bx" x="16" y="38" width="104" height="30" rx="3"/><text class="s" x="68" y="57" text-anchor="middle">event archive</text>
<path class="ln" d="M120,53 H140" marker-end="url(#r448h)"/>
<rect class="bxa" x="144" y="38" width="104" height="30" rx="3"/><text class="s" x="196" y="57" text-anchor="middle">Spark: 7-day sum</text>
<path class="ln" d="M248,53 H268" marker-end="url(#r448h)"/>
<rect class="bxo" x="272" y="38" width="104" height="30" rx="3"/><text class="s" x="324" y="57" text-anchor="middle">offline store</text>
<path class="ln" d="M376,53 H396" marker-end="url(#r448h)"/>
<rect class="bx" x="400" y="38" width="64" height="30" rx="3"/><text class="s" x="432" y="57" text-anchor="middle">PIT join</text>
<text class="s m" x="400" y="84">→ training set</text>
<rect class="bx" x="16" y="108" width="104" height="30" rx="3"/><text class="s" x="68" y="127" text-anchor="middle">Kafka events</text>
<path class="ln" d="M120,123 H140" marker-end="url(#r448h)"/>
<rect class="bxa" x="144" y="108" width="104" height="30" rx="3"/><text class="s" x="196" y="127" text-anchor="middle">Flink: 7-day sum</text>
<path class="ln" d="M248,123 H268" marker-end="url(#r448h)"/>
<rect class="bxo" x="272" y="108" width="104" height="30" rx="3"/><text class="s" x="324" y="127" text-anchor="middle">online store</text>
<path class="ln" d="M376,123 H396" marker-end="url(#r448h)"/>
<rect class="bx" x="400" y="108" width="64" height="30" rx="3"/><text class="s" x="432" y="127" text-anchor="middle">serving</text>
<text class="s m" x="400" y="154">→ predictions</text>
<path class="lw dash" d="M324,68 V108" marker-end="url(#r448i)"/>
<text class="s wa" x="332" y="92">parity check</text>
<line class="gr" x1="16" y1="172" x2="464" y2="172"/>
<text class="h" x="16" y="194">Same window, same edge cases</text>
<rect class="bx" x="16" y="206" width="140" height="46" rx="3"/><text class="s" x="86" y="226" text-anchor="middle">event time</text><text class="s m" x="86" y="242" text-anchor="middle">not arrival time</text>
<rect class="bx" x="168" y="206" width="140" height="46" rx="3"/><text class="s" x="238" y="226" text-anchor="middle">watermark</text><text class="s m" x="238" y="242" text-anchor="middle">late data policy</text>
<rect class="bx" x="320" y="206" width="144" height="46" rx="3"/><text class="s" x="392" y="226" text-anchor="middle">idempotent writes</text><text class="s m" x="392" y="242" text-anchor="middle">key + window</text>
</svg>
<figcaption>Batch and stream compute the same feature for different consumers; the parity check is what proves they still agree.</figcaption>
</figure>

## Choosing: batch or stream

The decision is economic, not aesthetic:

- Stream when staleness causes a costly wrong decision (fraud before the driver leaves, alerting, live ranking) and that cost exceeds the always-on infrastructure.
- Batch when hours of staleness are fine (nightly recommendations, reporting, training sets, backfills).
- Many teams run both: batch as the source of truth and the stream as an accelerator, with the batch overwriting the stream's output.

The questions to ask: How fresh must the answer be? Can the decision wait? Is the source replayable? Does the sink support idempotent writes? Who fixes it at 3 AM?

## Gotchas that actually bite

- **Non-idempotent retries**: a failed write that is retried duplicates rows. Every pipeline needs a rerun story.
- **Timezone and window definition**: `date(ts)` in UTC vs local shifts every daily aggregate by hours.
- **Partition explosion**: partitioning by `user_id` or by minute creates millions of tiny files.
- **Schema drift**: a new nullable column breaks a strict writer; evolve explicitly.
- **Skew**: one tenant with 80% of rows turns a 10-minute stage into 6 hours.
- **Exactly-once claims**: check the source and sink, not the sticker on the engine.
- **Silent late data**: incremental models that filter on `updated_at` drop late events forever.
- **Unbounded state**: a streaming join with no TTL grows until the job dies.

## Recall

1. Why does Spark cut a job into stages at a shuffle and not at a `filter`?
2. What is a watermark, and what happens to an event older than it?
3. Kafka says it keeps a 7-day log. What can a consumer do with that?
4. ETL vs ELT: what actually changes, and why did ELT become common?
5. Why is "exactly-once" never a property of the engine alone?
6. Why is a point-in-time join required when building training data?

<details><summary>Answers</summary>

1. A shuffle is a barrier: the reduce side needs the complete map output. `filter` is narrow, so it pipelines inside the same stage. Stages are separated only at wide dependencies.
2. A heuristic promise that events up to time t have arrived. An event with timestamp ≤ t is late; it is dropped or accepted only within allowed lateness.
3. Replay from any offset (reprocess, rebuild a state store, or start a new consumer), because records are kept by retention, not deleted on read.
4. Where the transform runs: before load (staging engine) or after load (warehouse compute). Cloud warehouses made compute elastic and storage cheap, so loading raw and transforming in SQL became cheaper and more flexible.
5. It requires a replayable source and a transactional or idempotent sink; the engine can only guarantee that its own state is affected once.
6. Otherwise a training row can see feature values from after its label time, which leaks the future and inflates offline metrics.

</details>

## Related on BackpropBytes

- Data Infrastructure (long read): `content/book/ch15/02-data-infrastructure.md` → `/notes/data-infrastructure.html`
- Where data lives: lakes, warehouses, lakehouses (topic 447)
- Orchestration lineage: cron → Airflow → asset-centric (topic 449)
- Versioning data like code (topic 450)
- Feature stores and training-serving skew (topic 451)
