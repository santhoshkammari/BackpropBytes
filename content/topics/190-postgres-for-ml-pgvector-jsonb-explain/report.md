# 190 — Postgres for ML — pgvector, JSONB, EXPLAIN ANALYZE

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

PostgreSQL for ML is the story of using a relational database as a feature store, vector store, and metadata store in one. Three capabilities make it work: **pgvector** for semantic similarity search, **JSONB** for flexible metadata, and **EXPLAIN ANALYZE** for tuning. pgvector is "an open-source PostgreSQL extension that adds native vector search to your existing database... keeping them alongside your relational data, preserving PostgreSQL's transactional guarantees, JOIN semantics, point-in-time recovery, and the full SQL query language." It adds a vector type, SQL distance operators, and two nearest-neighbor index types — **HNSW** and **IVFFlat** — plus half-precision, binary, and sparse vector types. The embedding side is the machine-learning model that "places semantically similar content close together in a high-dimensional numeric space"; the dimension configured in the PostgreSQL column must match the model's output. JSONB is the flexible half: unlike `json`, `jsonb` "does not preserve semantically-insignificant details such as whitespace," so it's normalized and indexable. Its two headline capabilities are **containment** (`@>` — "testing whether one jsonb document has contained within it another one") and **subscripts** (`->`, `->>` to pull out a field or value), both GIN-indexable. The third pillar, EXPLAIN ANALYZE, closes the loop: "the system includes a complex planner that tries to choose good plans," and `EXPLAIN ANALYZE` runs the query and reports actual timing so you can see whether the GIN or HNSW index won. Together: pgvector stores the embeddings and ranks by distance, JSONB stores the flexible metadata and filters by containment, and EXPLAIN ANALYZE tells you which index did the work and how long it took.

## Deep reads

### Source 1: Machine Learning Mastery — pgvector
**URL:** https://machinelearningmastery.com/building-vector-similarity-search-in-postgresql-with-pgvector/
- "A vector embedding is a list of floating-point numbers that represents the meaning of a piece of data."
- "pgvector is an open-source PostgreSQL extension that adds native vector search... preserving PostgreSQL's transactional guarantees, JOIN semantics, point-in-time recovery, and the full SQL query language."
- "The extension adds a vector data type... SQL distance operators for ordering query results by similarity, and two index types — HNSW and IVFFlat — for accelerating nearest-neighbor lookups at scale."
- "the dimension configured in your PostgreSQL column must exactly match the dimension the model produces."

### Source 2: PostgreSQL docs — 8.14. JSON Types
**URL:** https://www.postgresql.org/docs/current/datatype-json.html
- "jsonb does not preserve semantically-insignificant details such as whitespace."
- "Testing containment is an important capability of jsonb." — `@>` operator.
- "any update acquires a row-level lock on the whole row."
- Subscripts and GIN indexing for containment queries.

### Source 3: PostgreSQL docs — 14.1. Using EXPLAIN
**URL:** https://www.postgresql.org/docs/current/using-explain.html
- "Choosing the right plan to match the query structure and the properties of the data is absolutely critical for good performance."
- "You can use the EXPLAIN command to see what query plan the planner creates for any query."
- EXPLAIN ANALYZE subsection: runs the query and reports actual cost.

## The single fact

**Postgres for ML is one database doing three jobs: pgvector stores embeddings and ranks by distance (HNSW/IVFFlat), JSONB stores flexible, GIN-indexable metadata (containment `@>`, subscripts), and EXPLAIN ANALYZE measures which index the planner chose and at what cost.**

## What is still missing

- A full worked vector similarity search (HNSW vs IVFFlat trade-off) — lab work, not report text.
- The embedding model selection (which model, what dimension) — that's an ML-model decision, not a SQL one.
- The DSA group is next (item 191: Big-O, Big-Theta, Big-Omega notation).

## Next targets

- Item 191: "Big-O, Big-Theta, Big-Omega notation" (first DSA item)
