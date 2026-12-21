# 190 — Postgres for ML — pgvector, JSONB, EXPLAIN ANALYZE

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

PostgreSQL for ML is the story of using a relational database as a feature store, vector store, and metadata store in one. Three capabilities make it work: **pgvector** for semantic similarity search, **JSONB** for flexible metadata, and **EXPLAIN ANALYZE** for tuning. pgvector is "an open-source PostgreSQL extension that adds native vector search to your existing database... keeping them alongside your relational data, preserving PostgreSQL's transactional guarantees, JOIN semantics, point-in-time recovery, and the full SQL query language." It adds a vector type, SQL distance operators, and two nearest-neighbor index types — **HNSW** and **IVFFlat** — plus half-precision, binary, and sparse vector types. The embedding side is the machine-learning model that "places semantically similar content close together in a high-dimensional numeric space"; the dimension configured in the PostgreSQL column must match the model's output. JSONB is the flexible half: unlike `json`, `jsonb` "does not preserve semantically-insignificant details such as whitespace," so it's normalized and indexable. Its two headline capabilities are **containment** (`@>` — "testing whether one jsonb document has contained within it another one") and **subscripts** (`->`, `->>` to pull out a field or value), both GIN-indexable. The third pillar, EXPLAIN ANALYZE, closes the loop: "the system includes a complex planner that tries to choose good plans," and `EXPLAIN ANALYZE` runs the query and reports actual timing so you can see whether the GIN or HNSW index won. Together: pgvector stores the embeddings and ranks by distance, JSONB stores the flexible metadata and filters by containment, and EXPLAIN ANALYZE tells you which index did the work and how long it took.

<figure class="dg">
<svg viewBox="0 0 440 286" role="img" aria-label="A table row holds an id, an embedding vector and a jsonb metadata column. A query ranks by vector distance with an HNSW or IVFFlat index and filters metadata with @&gt; using a GIN index; EXPLAIN ANALYZE reports which index ran and how long it took."><title>A table row holds an id, an embedding vector and a jsonb metadata column. A query ranks by vector distance with an HNSW or IVFFlat index and filters metadata with @&gt; using a GIN index; EXPLAIN ANALYZE reports which index ran and how long it took.</title><desc>One table serves both lookups: the vector column is ranked by distance, the jsonb column is filtered by containment, and EXPLAIN ANALYZE wraps the whole query.</desc>
<defs><marker id="d189a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">One table, three jobs</text>
<rect class="bx" x="20" y="34" width="400" height="64" rx="4"/>
<path class="gr" d="M80,34 V98"/>
<path class="gr" d="M260,34 V98"/>
<path class="gr" d="M20,58 H420"/>
<text class="s" x="50" y="51" text-anchor="middle">id</text>
<text class="s" x="170" y="51" text-anchor="middle">embedding vector(n)</text>
<text class="s" x="340" y="51" text-anchor="middle">meta jsonb</text>
<text class="s mono" x="50" y="82" text-anchor="middle">1</text>
<text class="s mono" x="170" y="82" text-anchor="middle">[x₁, x₂, …, xₙ]</text>
<text class="s mono" x="340" y="82" text-anchor="middle">{key: value}</text>
<rect class="ln dash" x="10" y="112" width="420" height="164" rx="8"/>
<rect class="bxa" x="30" y="124" width="170" height="62" rx="6"/>
<text x="115" y="144" text-anchor="middle">rank by distance</text>
<text class="s mono" x="115" y="162" text-anchor="middle">ORDER BY distance</text>
<text class="s m" x="115" y="178" text-anchor="middle">HNSW or IVFFlat</text>
<rect class="bxa" x="240" y="124" width="170" height="62" rx="6"/>
<text x="325" y="144" text-anchor="middle">filter metadata</text>
<text class="s mono" x="325" y="162" text-anchor="middle">meta @&gt; '{...}'</text>
<text class="s m" x="325" y="178" text-anchor="middle">GIN index</text>
<path class="la" d="M170,98 L125,122" marker-end="url(#d189a)"/>
<path class="la" d="M340,98 L327,122" marker-end="url(#d189a)"/>
<rect class="bxo" x="130" y="212" width="180" height="32" rx="6"/>
<text x="220" y="233" text-anchor="middle">nearest matches</text>
<path class="la" d="M115,186 L178,210" marker-end="url(#d189a)"/>
<path class="la" d="M325,186 L262,210" marker-end="url(#d189a)"/>
<text class="s m" x="220" y="266" text-anchor="middle">EXPLAIN ANALYZE: which index ran, real time</text>
</svg>
<figcaption>One table serves both lookups: the vector column is ranked by distance, the jsonb column is filtered by containment, and EXPLAIN ANALYZE wraps the whole query.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 254" role="img" aria-label="The jsonb value with lang en and tags ml and db contains tags ml, so @&gt; returns true; it does not contain lang fr, so false. The -&gt; operator returns the tags array as jsonb and -&gt;&gt; returns lang as the text en."><title>The jsonb value with lang en and tags ml and db contains tags ml, so @&gt; returns true; it does not contain lang fr, so false. The -&gt; operator returns the tags array as jsonb and -&gt;&gt; returns lang as the text en.</title><desc>Containment (@&gt;) answers yes or no and can use a GIN index; the subscript operators pull out a field as jsonb (-&gt;) or as text (-&gt;&gt;).</desc>
<defs><marker id="d189b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">Querying one jsonb value</text>
<text class="s m" x="20" y="46">meta =</text>
<rect class="bx" x="70" y="32" width="350" height="24" rx="4"/>
<text class="s mono" x="245" y="49" text-anchor="middle">{"lang":"en","tags":["ml","db"]}</text>
<rect class="bxa" x="20" y="74" width="210" height="28" rx="5"/>
<text class="s mono" x="30" y="92">meta @&gt; '{"tags":["ml"]}'</text>
<path class="ln" d="M230,88 H262" marker-end="url(#d189b)"/>
<rect class="bxo" x="264" y="74" width="156" height="28" rx="5"/>
<text class="s mono ok" x="342" y="92" text-anchor="middle">true</text>
<rect class="bxa" x="20" y="114" width="210" height="28" rx="5"/>
<text class="s mono" x="30" y="132">meta @&gt; '{"lang":"fr"}'</text>
<path class="ln" d="M230,128 H262" marker-end="url(#d189b)"/>
<rect class="bxw" x="264" y="114" width="156" height="28" rx="5"/>
<text class="s mono wa" x="342" y="132" text-anchor="middle">false</text>
<rect class="bx" x="20" y="154" width="210" height="28" rx="5"/>
<text class="s mono" x="30" y="172">meta -&gt; 'tags'</text>
<path class="ln" d="M230,168 H262" marker-end="url(#d189b)"/>
<rect class="bx" x="264" y="154" width="156" height="28" rx="5"/>
<text class="s mono" x="342" y="172" text-anchor="middle">["ml","db"] (jsonb)</text>
<rect class="bx" x="20" y="194" width="210" height="28" rx="5"/>
<text class="s mono" x="30" y="212">meta -&gt;&gt; 'lang'</text>
<path class="ln" d="M230,208 H262" marker-end="url(#d189b)"/>
<rect class="bx" x="264" y="194" width="156" height="28" rx="5"/>
<text class="s mono" x="342" y="212" text-anchor="middle">en (text)</text>
<text class="s m" x="125" y="242" text-anchor="middle">@&gt; : contains?</text>
<text class="s m" x="342" y="242" text-anchor="middle">-&gt; / -&gt;&gt; : pull out</text>
</svg>
<figcaption>Containment (@&gt;) answers yes or no and can use a GIN index; the subscript operators pull out a field as jsonb (-&gt;) or as text (-&gt;&gt;).</figcaption>
</figure>

### Source 3: PostgreSQL docs — 14.1. Using EXPLAIN
**URL:** https://www.postgresql.org/docs/current/using-explain.html
- "Choosing the right plan to match the query structure and the properties of the data is absolutely critical for good performance."
- "You can use the EXPLAIN command to see what query plan the planner creates for any query."
- EXPLAIN ANALYZE subsection: runs the query and reports actual cost.

<figure class="dg">
<svg viewBox="0 0 440 304" role="img" aria-label="The planner turns a SQL query into a plan, for example a Seq Scan that reads every row or an Index Scan on a GIN or HNSW index. EXPLAIN shows the chosen plan without running it; EXPLAIN ANALYZE runs it and adds the real time."><title>The planner turns a SQL query into a plan, for example a Seq Scan that reads every row or an Index Scan on a GIN or HNSW index. EXPLAIN shows the chosen plan without running it; EXPLAIN ANALYZE runs it and adds the real time.</title><desc>EXPLAIN only shows the plan the planner picked; EXPLAIN ANALYZE also runs the query, so you see whether the index was used and what it really cost.</desc>
<defs><marker id="d189c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d189e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">Plan first, then measure</text>
<rect class="bx" x="150" y="34" width="140" height="30" rx="5"/>
<text x="220" y="54" text-anchor="middle">SQL query</text>
<path class="ln" d="M220,64 V84" marker-end="url(#d189c)"/>
<rect class="bxa" x="130" y="86" width="180" height="30" rx="5"/>
<text x="220" y="106" text-anchor="middle">planner</text>
<path class="ln" d="M190,116 L120,142" marker-end="url(#d189c)"/>
<path class="la" d="M250,116 L320,142" marker-end="url(#d189e)"/>
<text class="s m" x="124" y="106" text-anchor="end">picks a plan</text>
<rect class="bx" x="30" y="144" width="180" height="46" rx="5"/>
<text x="120" y="164" text-anchor="middle">Seq Scan</text>
<text class="s m" x="120" y="181" text-anchor="middle">read every row</text>
<rect class="bxo" x="230" y="144" width="180" height="46" rx="5"/>
<text x="320" y="164" text-anchor="middle">Index Scan</text>
<text class="s m" x="320" y="181" text-anchor="middle">GIN or HNSW index</text>
<text class="s ok" x="320" y="206" text-anchor="middle">chosen here</text>
<path class="ln dash" d="M290,212 L130,236" marker-end="url(#d189c)"/>
<path class="la" d="M320,212 V236" marker-end="url(#d189e)"/>
<rect class="bx" x="30" y="238" width="180" height="52" rx="5"/>
<text x="120" y="258" text-anchor="middle">EXPLAIN</text>
<text class="s m" x="120" y="276" text-anchor="middle">shows plan, no run</text>
<rect class="bxa" x="230" y="238" width="180" height="52" rx="5"/>
<text x="320" y="258" text-anchor="middle">EXPLAIN ANALYZE</text>
<text class="s" x="320" y="276" text-anchor="middle">runs it: real time</text>
</svg>
<figcaption>EXPLAIN only shows the plan the planner picked; EXPLAIN ANALYZE also runs the query, so you see whether the index was used and what it really cost.</figcaption>
</figure>

## The single fact

**Postgres for ML is one database doing three jobs: pgvector stores embeddings and ranks by distance (HNSW/IVFFlat), JSONB stores flexible, GIN-indexable metadata (containment `@>`, subscripts), and EXPLAIN ANALYZE measures which index the planner chose and at what cost.**

## What is still missing

- A full worked vector similarity search (HNSW vs IVFFlat trade-off) — lab work, not report text.
- The embedding model selection (which model, what dimension) — that's an ML-model decision, not a SQL one.
- The DSA group is next (item 191: Big-O, Big-Theta, Big-Omega notation).

## Next targets

- Item 191: "Big-O, Big-Theta, Big-Omega notation" (first DSA item)
