# 189 — Query optimization and indexes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An index is a precomputed structure that lets the query planner find matching rows faster than scanning the table. The PostgreSQL docs frame it as a trade-off: "Indexes are a common way to enhance database performance... but indexes also add overhead to the database system as a whole, so they should be used sensibly." The six index types serve six query shapes: **B-tree** is the default and handles equality and range queries (`< <= = >= >`, `BETWEEN`, `IN`, `IS NULL`, leading-anchored `LIKE 'foo%'`); **Hash** handles only equality; **GiST** is an infrastructure for geometric and nearest-neighbor searches (`ORDER BY location <-> point '(...)'`); **SP-GiST** covers quadtrees, k-d trees, radix trees and nearest-neighbor; **GIN** is an inverted index for multi-valued data (arrays, full-text) supporting `@>` containment; **BRIN** stores per-block-range min/max summaries for columns whose values correlate with physical row order (great on large, pre-sorted tables). Beyond type, the planner also has multicolumn indexes, ORDER BY indexes, combining multiple indexes, unique indexes, expression indexes, partial indexes, and index-only/covering indexes. The way to see what the planner actually chose is `EXPLAIN` (the plan it will use) and `EXPLAIN ANALYZE` (the plan it actually ran, with real timing). "Plan-reading is an art," but the two commands together tell you which index won and at what cost.

## Deep reads

### Source 1: PostgreSQL docs — 11.2. Index Types
**URL:** https://www.postgresql.org/docs/current/indexes-types.html
- "PostgreSQL provides several index types: B-tree, Hash, GiST, SP-GiST, GIN, BRIN, and the extension bloom."
- B-tree: "can handle equality and range queries... the query planner will consider using a B-tree index whenever an indexed column is involved in a comparison using `< <= = >= >`", plus `BETWEEN`, `IN`, `IS NULL`, `LIKE 'foo%'`.
- Hash: "can only handle simple equality comparisons."
- GiST: "nearest-neighbor searches, such as `SELECT * FROM places ORDER BY location <-> point '(101,456)' LIMIT 10;`"
- GIN: "inverted indexes... appropriate for data values that contain multiple component values, such as arrays."
- BRIN: "most effective for columns whose values are well-correlated with the physical order of the table rows."

### Source 2: PostgreSQL docs — Chapter 11. Indexes
**URL:** https://www.postgresql.org/docs/current/indexes.html
- "Indexes are a common way to enhance database performance. An index allows the database server to find and retrieve specific rows much faster than it could do without an index. But indexes also add overhead to the database system as a whole, so they should be used sensibly."
- Chapter outline: Index Types, Multicolumn Indexes, Indexes and ORDER BY, Combining Multiple Indexes, Unique Indexes, Indexes on Expressions, Partial Indexes, Index-Only Scans and Covering Indexes, Operator Classes, Examining Index Usage.

### Source 3: PostgreSQL docs — 14.1. Using EXPLAIN
**URL:** https://www.postgresql.org/docs/current/using-explain.html
- "PostgreSQL devises a query plan for each query it receives. Choosing the right plan to match the query structure and the properties of the data is absolutely critical for good performance, so the system includes a complex planner that tries to choose good plans."
- "You can use the EXPLAIN command to see what query plan the planner creates for any query."
- Subsections: EXPLAIN Basics, EXPLAIN ANALYZE, Caveats. "your estimated costs and row counts might vary slightly because ANALYZE's statistics are random samples rather than exact."

## The single fact

**Query optimization in PostgreSQL is choosing the right index type for the query shape (B-tree for equality/range, Hash for equality, GiST/SP-GiST for geometric/nearest-neighbor, GIN for multi-valued/arrays, BRIN for correlated columns), tuning it with multicolumn/partial/covering indexes, and measuring the result with EXPLAIN and EXPLAIN ANALYZE.**

## What is still missing

- A full worked EXPLAIN ANALYZE against a real table (lab work, not report text).
- The statistics the planner uses (ANALYZE, the cost model) — covered in §14.2, not this node.
- The next item: Postgres for ML.

## Next targets

- Item 190: "Postgres for ML — pgvector, JSONB, EXPLAIN ANALYZE" (the last SQL item)
