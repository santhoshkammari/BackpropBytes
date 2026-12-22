# 447 — Where data lives: lakes, warehouses, lakehouses

**Part:** 12 MLOps › Data Foundations
**Status:** done
**Written:** 2026-12-22
**Method:** primary docs first (AWS S3 docs, the Parquet format README, the Hive DDL manual, Delta's `PROTOCOL.md`, the Iceberg table spec), then the long read in the same section.

## What we are looking at

A dataset is bytes plus a story about those bytes. Object storage keeps the bytes safe and cheap. A file format says how to read one file. A table format says which files are in the table right now, and a catalog says where that list lives. A warehouse bundles all four behind one vendor. A lake gives you the first two and leaves the rest to you. A lakehouse keeps the open storage and adds the warehouse parts back as software.

That is the whole topic. The details are in who owns each layer.

## Three ways to keep a table

| | Data warehouse | Data lake | Lakehouse |
|---|---|---|---|
| Bytes live in | vendor-managed storage | object store (S3, GCS, ADLS) or HDFS | object store |
| File format | vendor's own columnar format | whatever you wrote: CSV, JSON, Parquet | open columnar: Parquet, ORC |
| Who knows the schema | the warehouse | the reader, at read time ("schema on read") | table format + catalog |
| Transactions | yes | no | yes (table format) |
| Time travel | usually yes | no | yes |
| Cost model | compute + storage from one vendor | commodity storage | commodity storage, compute of your choice |
| Typical tools | Snowflake, BigQuery, Redshift | Hive on S3/HDFS, Spark | Delta Lake, Iceberg, Hudi |

A warehouse is a closed system that happens to expose SQL. A lake is a pile of files that happens to look like a table if everyone agrees on the layout. The lakehouse is the bet that the table semantics can be moved out of the vendor and into an open format that any engine can read.

The historical failure mode of the lake is the "data swamp": files land in the bucket, the directory layout drifts, a job writes half a partition, and nobody can tell which files make up yesterday's table. The lakehouse fixes that with metadata, not with a new storage system.

## Object storage for ML: Amazon S3 fundamentals

S3 is the floor under almost every ML data stack, so it pays to know exactly what it is.

### Buckets, keys, objects

- An object is a value (any bytes) plus a key, a version id and metadata. A bucket holds any number of objects. Objects are immutable: you replace them, you never edit them in place.
- The namespace is a flat key-value map. There are no directories. `orders/2026/12/part-0.parquet` is one key whose name contains slashes. The console draws folders and calls prefixes "folders", but the prefix is a logical grouping, not a container: AWS's own docs describe a prefix as "similar to a directory name".
- Consequences: `mv` is a copy plus a delete, listing is an API call with cost, and a key can appear instantly with no parent directory. The classic Hive trick of encoding partition values in the path (`dt=2026-12-01/`) works precisely because slashes are just characters.

### Durability and availability

- S3 Standard is designed for 99.999999999% durability (11 nines) and 99.99% availability, backed by an SLA. Durability is about not losing data; availability is about being able to read it now. An ML team cares about both but should plan for the second: a job that cannot tolerate a read error needs retries.
- Standard-class data is stored redundantly across a minimum of three Availability Zones.

### Consistency

Before December 2020 S3 was eventually consistent for overwrites and list operations. That broke big-data jobs: a writer finishes, the reader lists the prefix, and half the files are missing. AWS added strong read-after-write consistency for all S3 GET, PUT and LIST operations on 1 December 2020, at no extra cost. This is the single change that made S3 a safe place to build a table format. Table formats still need a commit protocol, because consistency of one object does not make a multi-file write atomic.

### Throughput and scale

- S3 supports at least 3,500 PUT/COPY/POST/DELETE and 11,000 GET/HEAD requests per second per partitioned prefix, and scales higher as traffic grows.
- Requests are spread over prefixes. Keys that all begin with the same long prefix can share one partition; spreading keys across prefixes helps S3 partition them in parallel. While a prefix scales up, clients can see 503 Slow Down errors; retry with backoff.
- A single PUT is capped at 5 GB. Larger objects use multipart upload (parts of 5 MiB to 5 GiB, up to 10,000 parts), which is also how you get parallel uploads and resumable transfers. The documented maximum object size is 50 TB, and the docs note the real limit is 53.7 TB (10,000 parts × 5 GiB).
- Uploads are billed per request and per GB stored. Data transfer in is free; transfer out is not. Lifecycle rules move objects to cheaper classes (Infrequent Access, Glacier) or expire them. Versioning keeps every overwrite, which protects against accidental deletes and also quietly multiplies storage cost.

### Why ML teams live on S3

One bucket is readable from Spark, PyTorch, DuckDB, Polars and every hosted service; storage is decoupled from compute so you can start and stop expensive clusters; the data is durable enough that nobody keeps a second copy. The price is the missing file-system semantics: no atomic rename, no directory locks, no cheap recursive delete. Every table format on the lake is a workaround for those three gaps.

## Parquet + Hive metastore (2013)

### Parquet: the file format that made the lake possible

Parquet was created at Twitter with Cloudera in 2013 (the format README carries "Copyright 2013 Twitter, Cloudera and other contributors") and became an Apache top-level project in 2015. It is a column-oriented file format designed for the Hadoop ecosystem, with nested records handled by the record shredding and assembly ideas from Google's Dremel paper.

The layout, from the Parquet format README:

```
4-byte magic "PAR1"
<column 1 chunk 1> ... <column N chunk 1>
<column 1 chunk 2> ... <column N chunk 2>
...
<file metadata>
4-byte length of file metadata (little endian)
4-byte magic "PAR1"
```

- A file is one or more **row groups**. A row group has exactly one **column chunk** per column. A column chunk is a run of **pages**, and a page is the unit of encoding and compression.
- Metadata is written after the data, so a writer streams in one pass; a reader seeks to the end, reads the footer, and then reads only the column chunks it needs. That is the whole trick: projecting three columns out of three hundred touches only those three column chunks.
- The footer holds the schema, the row-group/column-chunk offsets and per-column statistics (min/max, null counts). Those statistics are what let an engine skip a row group or a page without reading it.
- Recommended sizing in the README: row groups of 512 MB to 1 GB, data pages around 8 KB.
- Nested data uses definition and repetition levels; nulls live in the definition levels rather than in the values.

Parquet is a **file** format. It knows nothing about which files make a table, it has no transactions across files, and it has no notion of a version. That is the gap the next two layers fill.

### Hive: the directory is the table

Hive (from Facebook, later Apache) put a SQL layer over Hadoop. Its table model is the important part:

- A table is a directory. A partitioned table is a tree of directories, one per distinct combination of partition values: `CREATE TABLE ... PARTITIONED BY (dt STRING, country STRING)` produces paths like `.../page_view/dt=2026-12-01/country=IN/`.
- The **metastore** stores table names, columns, types, SerDe, storage format, partition list and locations. It is backed by a relational database through an ORM layer (DataNucleus historically; PostgreSQL, MySQL, Oracle, Derby and others are supported), and clients talk to it over Thrift (default port 9083). Since Hive 3.0 the metastore can run as a standalone service, separate from the Hive query engine.
- Engines do not need Hive to query Hive tables: Spark, Trino, Presto, Impala and Flink all speak to the same metastore and read the same directories.

What you get: schema, partitions, pruning by partition, and a shared name for the data.

What you do not get:

- **No atomic commit across files.** A writer creates many files; a reader can see half of them. The workaround is "write to a staging directory, then rename", which is exactly the operation object stores do not provide atomically.
- **No time travel.** Once files are overwritten or a partition is dropped, the old table is gone.
- **No row-level updates or deletes** (except Hive's separate ACID table machinery, which requires ORC and a different mode of operation).
- **Listing is the table.** Readers list directories to find files. On S3 that is slow and costs money, and any stray file dropped into the directory silently becomes part of the table.
- **Schema drift.** The metastore and the files can disagree; the metastore is a separate service that can be changed without touching the data.

This stack was the standard lake for a decade, and it still runs a lot of production. Its weakness is exactly the list above: the table is a convention, not a fact.

## Lakehouse table formats: Delta Lake and Iceberg

The core idea both formats share: keep the data as ordinary Parquet files, and add a small append-only metadata log. A **snapshot** is a list of data files plus schema and stats. A **commit** writes the new metadata first, then atomically flips a pointer. Readers never see a partial write. Old snapshots stay around for time travel until you clean them up.

This is the same MVCC idea as a database, implemented over immutable objects.

### Delta Lake

Delta Lake was launched by Databricks in April 2019 and is now a Linux Foundation project. Its metadata is the **transaction log**, a `_delta_log/` directory next to the data:

```
my_table/
  part-00000.parquet
  part-00001.parquet
  _delta_log/
    00000000000000000000.json
    00000000000000000001.json
    00000000000000000010.checkpoint.parquet
```

- Each JSON line is an **action**: `add` a file, `remove` a file, `metaData` (schema change), `protocol` (reader/writer version), `commitInfo`, `txn`, and so on.
- The state of the table at version N is the result of replaying the log from the last checkpoint up to N. Checkpoints (every 10 commits by default) squash the log into Parquet so replay stays cheap.
- A writer must win an atomic "create the next version file" race; readers take a snapshot and never block. The protocol specifies serializable writes and snapshot-isolated reads.
- `versionAsOf` / `timestampAsOf` give time travel: just read an older version.
- `VACUUM` deletes data files that no longer appear in any snapshot, with a default retention of 7 days (and log retention defaults to 30 days). Until you vacuum, "deleted" data is still readable by time travel, which is both the feature and the privacy risk.

Delta also added schema enforcement and evolution, `MERGE`/`UPDATE`/`DELETE`, deletion vectors (a bitmap of deleted rows instead of rewriting a file), change data feed, and column mapping.

### Apache Iceberg

Iceberg started at Netflix in 2017 to fix the Hive table model, was donated to the Apache Software Foundation in November 2018, and became a top-level project in May 2020.

Its metadata is a tree rather than a single log:

```
catalog (HMS, Glue, REST, JDBC, Nessie ...)
  └── metadata.json            ← current pointer, schema, partition spec, snapshot list
        └── manifest list (Avro)   ← one entry per manifest, with partition summaries
              └── manifest (Avro)  ← data file paths, partition values, column stats
                    └── data files (Parquet, ORC, Avro)
```

- A **snapshot** is a complete set of manifests. Each commit writes new metadata and a new snapshot, and the catalog moves its pointer. Readers resolve the pointer once and see a stable table.
- **Hidden partitioning**: partitions are defined by transforms (`days(ts)`, `bucket(16, user_id)`) applied by the writer. Queries filter on the source column; Iceberg prunes files using manifest summaries. Users never write `WHERE dt = ...` to get pruning, and the layout can change without rewriting queries.
- **Catalogs are pluggable.** The Hive metastore stores only a pointer property (`metadata_location`) and uses `lockTable` for commits; Glue and JDBC catalogs do the same job differently. The **REST catalog** puts the whole catalog behind an HTTP API, so one client implementation works with any compliant server and credentials stay on the server side.
- **Spec versions.** v1 is the original; v2 added row-level deletes, sequence numbers and merge-on-read; v3 adds nanosecond timestamps, `unknown`, `variant`, `geometry`/`geography`, default values, multi-argument transforms, row lineage, binary deletion vectors and table encryption keys. The spec states that v1, v2 and v3 are complete and adopted, and v4 is under active development.

Iceberg's selling point was never "a new file format". It was that the table definition is a first-class, engine-neutral document, so Spark, Trino, Flink, Snowflake, BigQuery and DuckDB can all read the same table.

### Delta vs Iceberg, in one table

| | Delta Lake | Apache Iceberg |
|---|---|---|
| Table metadata | `_delta_log` JSON + Parquet checkpoints | `metadata.json` + manifest list + manifests (Avro) |
| Catalog role | optional; path-addressable | pointer to current metadata; HMS, Glue, REST, JDBC, Nessie |
| Partitioning | Hive-style or generated columns / liquid clustering | hidden partition transforms, evolvable |
| Time travel | version or timestamp | snapshot id or timestamp |
| Deletes | copy-on-write, deletion vectors | position deletes, equality deletes, v3 deletion vectors |
| Interop mechanism | UniForm (writes Iceberg/Hudi metadata) | native for many engines; XTable can add others |

Both are open specifications, both store data as Parquet, and both give the same headline features: ACID, schema evolution, time travel, scalable metadata. The choice is mostly about which engines your team uses and where the catalog lives, not about the file layout.

## 2025–26: Iceberg as the interop layer

The interesting recent shift is that Iceberg's metadata model is becoming the common language, even for engines that write something else.

- **REST catalog** standardises the catalog API. Instead of every engine implementing HMS or Glue, a server speaks HTTP and every client works. This is why so many vendors now offer "Iceberg REST" endpoints.
- **Delta UniForm (Universal Format)** makes Delta tables readable as Iceberg (and Hudi) tables. Delta writes an extra set of Iceberg metadata next to `_delta_log` after each commit (asynchronously), so an Iceberg client can read the Delta table read-only while Delta remains the writer. Requirements from the Delta docs: column mapping enabled, `minReaderVersion` at least 2, `minWriterVersion` at least 7, a Delta writer version that supports it, and a catalog (such as the Hive metastore) to expose the table. The generated metadata lives at `<table-path>/metadata/v<version>-<uuid>.metadata.json`. It does not work with deletion vectors, and Hudi conversion is in preview. Iceberg compatibility V2 (`IcebergCompatV2`) is the table property that turns it on.
- **Apache XTable** (formerly OneTable, now incubating at the ASF) goes further: it translates metadata omni-directionally between Delta, Hudi and Iceberg, so you can pick one primary writer format and expose the others read-only. Its own FAQ lists the same caveats: no merge-on-read Hudi/Iceberg tables, no Delta deletion vectors, and commit timestamps that do not match exactly across formats.

The practical reading for 2025–26: write in whichever format your main engine likes best, but assume the table will be read by something else. The metadata is now the product; the file layout is commodity.

## What this means for ML work

- **Reproducibility.** A training run should name a snapshot, not a path: `snapshot-id` for Iceberg, version for Delta. "Train on `s3://bucket/features`" is not a reproducible statement; the path changes under you.
- **Small files.** Streaming and frequent micro-batches create thousands of tiny Parquet files. Every table format needs compaction (`OPTIMIZE`, `rewrite_data_files`); without it, planning costs more than reading.
- **Read only what you need.** Columnar files plus column statistics are why a feature query that touches 5 of 400 columns is cheap. Keep wide tables wide; do not serialise everything into one JSON column.
- **Deletes and privacy.** Time travel keeps deleted rows readable until vacuum/expire. A GDPR delete request must expire snapshots too, not just run `DELETE`.
- **The catalog is a dependency.** If the metastore is down, the data is still in S3 but the table does not exist. Treat the catalog as production infrastructure.
- **Don't confuse data versioning with table versioning.** DVC and lakeFS version whole files/directories for experiments; Delta/Iceberg version a table for engines. Most serious ML stacks use both.

## Sources

- AWS S3 User Guide: https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingObjects.html, `optimizing-performance.html`, `organizing-objects.html`, `upload-objects.html`, `DataDurability.html`
- AWS News Blog, "Amazon S3 Update – Strong Read-After-Write Consistency" (2 Dec 2020): https://aws.amazon.com/blogs/aws/amazon-s3-update-strong-read-after-write-consistency/
- Apache Parquet format README: https://github.com/apache/parquet-format/blob/master/README.md ; docs: https://parquet.apache.org/docs/
- Hive LanguageManual DDL: https://cwiki.apache.org/confluence/display/Hive/LanguageManual+DDL
- Hive Metastore 3.0 administration: https://cwiki.apache.org/confluence/display/Hive/AdminManual+Metastore+3.0+Administration
- Delta Lake protocol: https://github.com/delta-io/delta/blob/master/PROTOCOL.md ; docs: https://docs.delta.io/latest/
- Delta UniForm: https://docs.delta.io/latest/delta-uniform.html
- Apache Iceberg table spec: https://github.com/apache/iceberg/blob/main/format/spec.md ; docs: https://iceberg.apache.org/docs/latest/
- Iceberg REST catalog: https://iceberg.apache.org/docs/latest/rest-catalog/
- Apache XTable: https://xtable.apache.org/
- Long read in this section: `content/book/ch15/02-data-infrastructure.md`
