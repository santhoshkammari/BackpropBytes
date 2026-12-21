# 189 — Query optimization and indexes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An index is a precomputed structure that lets the query planner find matching rows faster than scanning the table. The PostgreSQL docs frame it as a trade-off: "Indexes are a common way to enhance database performance... but indexes also add overhead to the database system as a whole, so they should be used sensibly." The six index types serve six query shapes: **B-tree** is the default and handles equality and range queries (`< <= = >= >`, `BETWEEN`, `IN`, `IS NULL`, leading-anchored `LIKE 'foo%'`); **Hash** handles only equality; **GiST** is an infrastructure for geometric and nearest-neighbor searches (`ORDER BY location <-> point '(...)'`); **SP-GiST** covers quadtrees, k-d trees, radix trees and nearest-neighbor; **GIN** is an inverted index for multi-valued data (arrays, full-text) supporting `@>` containment; **BRIN** stores per-block-range min/max summaries for columns whose values correlate with physical row order (great on large, pre-sorted tables). Beyond type, the planner also has multicolumn indexes, ORDER BY indexes, combining multiple indexes, unique indexes, expression indexes, partial indexes, and index-only/covering indexes. The way to see what the planner actually chose is `EXPLAIN` (the plan it will use) and `EXPLAIN ANALYZE` (the plan it actually ran, with real timing). "Plan-reading is an art," but the two commands together tell you which index won and at what cost.

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="A B-tree with root keys 30 and 60 and three sorted leaves: 10 20; 30 40 50; 60 70 80. For k between 35 and 65 the search goes from the root to the middle leaf, reads 40 and 50, follows the link to the next leaf, reads 60 and stops at 70."><title>A B-tree with root keys 30 and 60 and three sorted leaves: 10 20; 30 40 50; 60 70 80. For k between 35 and 65 the search goes from the root to the middle leaf, reads 40 and 50, follows the link to the next leaf, reads 60 and stops at 70.</title><desc>The index walks down to the first match, then reads the sorted leaves left to right and stops past the range end.</desc>
<defs><marker id="d188am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d188aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="230" y="20" text-anchor="middle" class="s mono ac">WHERE k BETWEEN 35 AND 65</text>
<rect class="bxa" x="170" y="36" width="120" height="30" rx="4"/>
<path class="ln" d="M230,36V66"/>
<text x="200" y="56" text-anchor="middle" class="s">30</text>
<text x="260" y="56" text-anchor="middle" class="s">60</text>
<rect class="bx" x="20" y="130" width="80" height="30" rx="4"/>
<text x="40" y="150" text-anchor="middle" class="s">10</text>
<path class="ln" d="M60,130V160"/>
<text x="80" y="150" text-anchor="middle" class="s">20</text>
<rect class="bx" x="170" y="130" width="120" height="30" rx="4"/>
<text x="190" y="150" text-anchor="middle" class="s">30</text>
<rect class="bxo" x="213" y="133" width="34" height="24" rx="3"/>
<path class="ln" d="M210,130V160"/>
<text x="230" y="150" text-anchor="middle" class="s">40</text>
<rect class="bxo" x="253" y="133" width="34" height="24" rx="3"/>
<path class="ln" d="M250,130V160"/>
<text x="270" y="150" text-anchor="middle" class="s">50</text>
<rect class="bx" x="320" y="130" width="120" height="30" rx="4"/>
<rect class="bxo" x="323" y="133" width="34" height="24" rx="3"/>
<text x="340" y="150" text-anchor="middle" class="s">60</text>
<path class="ln" d="M360,130V160"/>
<text x="380" y="150" text-anchor="middle" class="s">70</text>
<path class="ln" d="M400,130V160"/>
<text x="420" y="150" text-anchor="middle" class="s">80</text>
<path class="ln" d="M180,66L66,127" marker-end="url(#d188am)"/>
<path class="la" d="M230,66V127" marker-end="url(#d188aa)"/>
<path class="ln" d="M280,66L372,127" marker-end="url(#d188am)"/>
<path class="ln" d="M100,145H168" marker-end="url(#d188am)"/>
<path class="la" d="M290,145H318" marker-end="url(#d188aa)"/>
<text x="380" y="176" text-anchor="middle" class="s wa">stop</text>
<text x="160" y="101" text-anchor="end" class="s m">&lt; 30</text>
<text x="238" y="101" class="s m">30 to 59</text>
<text x="338" y="101" class="s m">&gt;= 60</text>
<text x="230" y="204" text-anchor="middle" class="s ok">index: root + 2 leaves, finds 40, 50, 60</text>
<text x="230" y="222" text-anchor="middle" class="s wa">seq scan: reads all 8 keys</text>
</svg>
<figcaption>The index walks down to the first match, then reads the sorted leaves left to right and stops past the range end.</figcaption>
</figure>

## Deep reads

### Source 1: PostgreSQL docs — 11.2. Index Types
**URL:** https://www.postgresql.org/docs/current/indexes-types.html
- "PostgreSQL provides several index types: B-tree, Hash, GiST, SP-GiST, GIN, BRIN, and the extension bloom."
- B-tree: "can handle equality and range queries... the query planner will consider using a B-tree index whenever an indexed column is involved in a comparison using `< <= = >= >`", plus `BETWEEN`, `IN`, `IS NULL`, `LIKE 'foo%'`.
- Hash: "can only handle simple equality comparisons."
- GiST: "nearest-neighbor searches, such as `SELECT * FROM places ORDER BY location <-> point '(101,456)' LIMIT 10;`"
- GIN: "inverted indexes... appropriate for data values that contain multiple component values, such as arrays."
- BRIN: "most effective for columns whose values are well-correlated with the physical order of the table rows."

<figure class="dg">
<svg viewBox="0 0 440 262" role="img" aria-label="BRIN keeps min and max per block range. With rows sorted by day the ranges hold 1 to 10, 11 to 20, 21 to 30, 31 to 40, so WHERE day = 25 reads only the third range. With the same rows shuffled every range spans 1 to 40 and all four must be read."><title>BRIN keeps min and max per block range. With rows sorted by day the ranges hold 1 to 10, 11 to 20, 21 to 30, 31 to 40, so WHERE day = 25 reads only the third range. With the same rows shuffled every range spans 1 to 40 and all four must be read.</title><desc>BRIN skips a block range only when its min to max cannot hold the value, which works when values follow the row order.</desc>
<text x="220" y="18" text-anchor="middle" class="s mono ac">WHERE day = 25</text>
<text x="220" y="40" text-anchor="middle" class="s ok">rows sorted by day</text>
<rect class="bx" x="20" y="50" width="95" height="44" rx="4"/>
<text x="67.5" y="68" text-anchor="middle" class="s">min 1</text>
<text x="67.5" y="86" text-anchor="middle" class="s">max 10</text>
<text x="67.5" y="112" text-anchor="middle" class="s m">skip</text>
<rect class="bx" x="125" y="50" width="95" height="44" rx="4"/>
<text x="172.5" y="68" text-anchor="middle" class="s">min 11</text>
<text x="172.5" y="86" text-anchor="middle" class="s">max 20</text>
<text x="172.5" y="112" text-anchor="middle" class="s m">skip</text>
<rect class="bxo" x="230" y="50" width="95" height="44" rx="4"/>
<text x="277.5" y="68" text-anchor="middle" class="s">min 21</text>
<text x="277.5" y="86" text-anchor="middle" class="s">max 30</text>
<text x="277.5" y="112" text-anchor="middle" class="s ok">read</text>
<rect class="bx" x="335" y="50" width="95" height="44" rx="4"/>
<text x="382.5" y="68" text-anchor="middle" class="s">min 31</text>
<text x="382.5" y="86" text-anchor="middle" class="s">max 40</text>
<text x="382.5" y="112" text-anchor="middle" class="s m">skip</text>
<text x="220" y="150" text-anchor="middle" class="s wa">same rows shuffled</text>
<rect class="bxw" x="20" y="160" width="95" height="44" rx="4"/>
<text x="67.5" y="178" text-anchor="middle" class="s">min 1</text>
<text x="67.5" y="196" text-anchor="middle" class="s">max 40</text>
<text x="67.5" y="222" text-anchor="middle" class="s wa">read</text>
<rect class="bxw" x="125" y="160" width="95" height="44" rx="4"/>
<text x="172.5" y="178" text-anchor="middle" class="s">min 1</text>
<text x="172.5" y="196" text-anchor="middle" class="s">max 40</text>
<text x="172.5" y="222" text-anchor="middle" class="s wa">read</text>
<rect class="bxw" x="230" y="160" width="95" height="44" rx="4"/>
<text x="277.5" y="178" text-anchor="middle" class="s">min 1</text>
<text x="277.5" y="196" text-anchor="middle" class="s">max 40</text>
<text x="277.5" y="222" text-anchor="middle" class="s wa">read</text>
<rect class="bxw" x="335" y="160" width="95" height="44" rx="4"/>
<text x="382.5" y="178" text-anchor="middle" class="s">min 1</text>
<text x="382.5" y="196" text-anchor="middle" class="s">max 40</text>
<text x="382.5" y="222" text-anchor="middle" class="s wa">read</text>
<text x="220" y="252" text-anchor="middle" class="s m">BRIN keeps only min/max per block range</text>
</svg>
<figcaption>BRIN skips a block range only when its min to max cannot hold the value, which works when values follow the row order.</figcaption>
</figure>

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
