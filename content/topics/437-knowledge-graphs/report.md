# Knowledge graphs

**Part:** 11 Retrieval, Search & Generative Models · **Status:** done · **Method:** primary specs (W3C, ISO), papers (arXiv, NIPS, ICML, ICLR), and reference articles; every number below is taken from the source paper or spec and cross-checked against a second one.

A knowledge graph (KG) is a knowledge base whose data model is a graph: entities are nodes, relations are edges, and a fact is a triple or a property-bearing edge. The term is used loosely in industry and precisely in research, but the core idea is stable: put facts in a structure you can traverse, query and learn from.

Three things make KGs worth a whole topic:

1. **Representation.** One fact can be written as an RDF triple, a property-graph edge, or a SQL row. The choice changes what you can express and how you query it.
2. **Query.** Graph patterns generalise joins: you draw the shape of the answer and the engine finds every matching subgraph.
3. **Learning.** Embedding a KG into vectors turns symbolic facts into geometry, so you can predict missing links and feed neural models.

This note follows those three, then ends with how KGs ground LLM generation.

---

## 1. Graphs, schemas, and what a KG actually is

A graph is a pair `G = (V, E)` of vertices and edges. The vocabulary that matters later:

- **Directed graph (digraph):** an edge is an ordered pair `(u, v)`; `u → v` is not `v → u`.
- **Multigraph:** parallel edges between the same pair are allowed, and so are self-loops.
- **Degree:** the number of edge-endpoints at a vertex; a loop contributes 2.
- **Path:** a sequence of edges joining a sequence of vertices; a *directed path* respects the edge directions.
- **Connected component:** a maximal connected subgraph; the components partition the vertices.
- **Bipartite graph:** vertices split into two sets `U` and `V` so every edge joins `U` to `V`.
- **Adjacency matrix:** `A[i, j] = 1` (or a weight) when `i → j` is an edge.
- **Graph isomorphism:** a bijection of vertices that preserves edges; deciding it is not known to be easy in general.
- **Hypergraph:** an edge can join any number of vertices, not just two.

A KG is normally a **directed, labelled multigraph**: nodes are entities (and classes, and literals), edges are relations with a label, and the same pair of nodes may be joined by several different relations. A useful mental model is the **bipartite view**: put entities on one side and a node per fact on the other. Each fact node has one `head` edge and one `tail` edge, which is exactly an RDF triple `(subject, predicate, object)` written as a node plus two edges.

### The two layers: schema and data

Databases separate the schema from the rows. KGs do the same, with the names of description logic: the **TBox** (terminology: classes, properties, axioms) and the **ABox** (assertions: individual facts).

- [RDF Schema (RDFS)](https://www.w3.org/TR/rdf-schema/) adds `rdfs:Class`, `rdfs:subClassOf`, `rdfs:domain`, `rdfs:range`, and `rdfs:subPropertyOf`.
- [OWL 2](https://www.w3.org/TR/owl2-overview/) adds class constructors (union, intersection, complement), cardinalities, equivalence and disjointness, and property characteristics (inverse, transitive, symmetric, functional).
- [SHACL](https://www.w3.org/TR/shacl/) is for **validation**, not inference: shapes say a node of class `Person` must have exactly one `name` (a string) and at most two `knows` edges, and a validator reports the nodes that break the shape.

A schema buys three things: consistency checks, inference (a `Dog` is an `Animal` if `subClassOf` says so), and a contract for downstream consumers. Wikidata, for example, names items with `Q…` ids and properties with `P…` ids, and a statement can carry qualifiers and references on top of the main value; the example on Wikidata's own help page is `Q7186 (Marie Curie) P106 (occupation) Q169470 (physicist)`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two layers: a schema with classes Person and Organization joined by worksAt, and instance data Alice works at Acme, which is located in Bengaluru.">
<defs><marker id="kg1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Schema: what can be said</text>
<rect class="bxa" x="30" y="40" width="100" height="30" rx="6"/>
<text x="80" y="60" text-anchor="middle">Person</text>
<rect class="bxa" x="220" y="40" width="130" height="30" rx="6"/>
<text x="285" y="60" text-anchor="middle">Organization</text>
<path class="la" d="M130,55 H220" marker-end="url(#kg1a)"/>
<text class="s m" x="175" y="48" text-anchor="middle">worksAt</text>
<text class="s m" x="30" y="92">domain Person · range Organization</text>
<text class="h" x="20" y="130">Data: what is said</text>
<rect class="bx" x="30" y="148" width="90" height="30" rx="6"/>
<text x="75" y="168" text-anchor="middle">Alice</text>
<rect class="bx" x="190" y="148" width="90" height="30" rx="6"/>
<text x="235" y="168" text-anchor="middle">Acme</text>
<rect class="bx" x="350" y="148" width="100" height="30" rx="6"/>
<text x="400" y="168" text-anchor="middle">Bengaluru</text>
<path class="ln" d="M120,163 H190" marker-end="url(#kg1a)"/>
<text class="s m" x="155" y="156" text-anchor="middle">worksAt</text>
<path class="ln" d="M280,163 H350" marker-end="url(#kg1a)"/>
<text class="s m" x="315" y="156" text-anchor="middle">locatedIn</text>
<text class="s m" x="30" y="212">Alice is a Person and Acme an Organization,</text>
<text class="s m" x="30" y="232">so the fact fits the schema.</text>
<text class="s m" x="30" y="266">The schema constrains; the data asserts.</text>
</svg>
<figcaption>The schema declares legal classes and properties; the data is one concrete graph that follows it.</figcaption>
</figure>

### Where KGs come from

- **Curated / community:** Wikidata (about 124 million content pages as of the live statistics API), Freebase (now read-only; it had 88 million entities, 20 thousand relations and 126 million triples, the numbers RoG reports for its Freebase snapshot).
- **Extracted:** DBpedia pulls structure out of Wikipedia; YAGO out of Wikidata and Schema.org, with mappings and rules.
- **Enterprise / search:** Google's Knowledge Graph launched on 16 May 2012 with "more than 500 million objects" and "more than 3.5 billion facts" built on Freebase, Wikipedia and the CIA World Factbook.
- **Constructed by models:** entity and relation extraction from text or tables, then entity linking and resolution. Incompleteness is normal, which is why the open-world assumption is the default: a missing triple means *unknown*, not *false*.

---

## 2. RDF and property graphs

### RDF: one triple at a time

[RDF 1.1 Concepts](https://www.w3.org/TR/rdf11-concepts/) defines the abstract syntax:

- An **RDF triple** is `(subject, predicate, object)`: the subject is an IRI or a blank node, the predicate is an IRI, the object is an IRI, a literal or a blank node.
- An **RDF graph** is a *set* of triples (duplicates collapse).
- An **RDF dataset** is one default graph plus zero or more **named graphs**, each named by an IRI or blank node.
- A **literal** is a lexical form, a datatype IRI, and (only for `rdf:langString`) a language tag. `"1"^^xsd:integer` and `"01"^^xsd:integer` have the same value but are different RDF terms.
- A **blank node** is an existential variable with no global name. Two files that both use `_:b1` do not mean the same thing; skolemisation replaces them with fresh IRIs when identity must persist.

RDF 1.2 (the next version, a W3C Candidate Recommendation) adds **triple terms**: a triple can appear in the object position of another triple, which makes it possible to attach metadata (source, confidence, time) to a fact without the old reification dance.

Serialisations: Turtle (the human-friendly one), N-Triples (one triple per line), TriG (datasets), JSON-LD (JSON with a `@context` that maps keys to IRIs), RDF/XML.

### Property graphs: one edge with its own fields

A [property graph](https://en.wikipedia.org/wiki/Property_graph) (labelled property graph, attributed graph) is a directed multigraph where:

- nodes have zero or more **labels** and a set of **properties** (key → value),
- relationships (arcs) have exactly one **type**, a source and a target, and their own properties.

That last point is the practical difference. An edge can say `WORKS_AT {since: 2019, role: "engineer"}` directly. In RDF the same information needs a reified node (or a triple term in RDF 1.2).

### Query languages and standards

| | RDF | Property graph |
|---|---|---|
| Fact | triple | edge with properties |
| Identity | global IRI | local / application id |
| Schema | RDFS, OWL, SHACL | optional, application-defined |
| Query | SPARQL (W3C) | Cypher, GQL, Gremlin, SQL/PGQ |
| Strength | merge, exchange, standards | compact, fast traversal, attributes on edges |
| Weakness | reification is verbose | no shared global identity |

- **SPARQL 1.1** is the W3C standard for RDF: query forms `SELECT`, `CONSTRUCT`, `ASK`, `DESCRIBE`, plus update, protocol, and federation.
- **Cypher** was developed by Neo4j and published as the **openCypher** specification; openCypher calls it the most widely adopted query language for property graph databases.
- **Gremlin** (Apache TinkerPop) is a traversal language that works for property graphs and for any graph implementing the TinkerPop machine.
- **GQL** is now a real ISO standard: ISO/IEC 39075:2024, published 12 April 2024. **SQL/PGQ** (ISO/IEC 9075-16:2023) is the smaller version embedded in SQL:2023: graph patterns inside an SQL `SELECT`.

The two models can be mapped into each other, but not losslessly: RDF's blank nodes and named graphs have no natural property-graph equivalent, and a property graph's multi-valued node properties need extra triples. Choose by operation: RDF when you need to merge data from many sources with agreed vocabularies, property graphs when you need fast, attribute-rich traversals.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The same fact written twice: RDF as a subject-predicate-object triple plus a name literal, and a property graph as two nodes joined by a WORKS_AT edge carrying since 2019.">
<defs><marker id="kg2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">RDF: everything is a triple</text>
<rect class="bxa" x="30" y="40" width="100" height="28" rx="6"/>
<text x="80" y="59" text-anchor="middle">ex:Alice</text>
<rect class="bx" x="190" y="40" width="110" height="28" rx="6"/>
<text x="245" y="59" text-anchor="middle">ex:worksAt</text>
<rect class="bxa" x="360" y="40" width="100" height="28" rx="6"/>
<text x="410" y="59" text-anchor="middle">ex:Acme</text>
<path class="ln" d="M130,54 H190" marker-end="url(#kg2a)"/>
<path class="ln" d="M300,54 H360" marker-end="url(#kg2a)"/>
<text class="s m" x="20" y="90">subject → predicate → object, one fact per line</text>
<rect class="bx" x="340" y="104" width="130" height="28" rx="6"/>
<text x="405" y="123" text-anchor="middle">&quot;Acme Corp&quot;</text>
<path class="ln" d="M410,68 V104" marker-end="url(#kg2a)"/>
<text class="s m" x="330" y="120" text-anchor="end">ex:name</text>
<text class="h" x="20" y="170">Property graph: edges carry properties</text>
<rect class="bxa" x="30" y="188" width="120" height="44" rx="8"/>
<text x="90" y="206" text-anchor="middle">Alice</text>
<text class="s m" x="90" y="223" text-anchor="middle">name: &quot;Alice&quot;</text>
<rect class="bxa" x="330" y="188" width="120" height="44" rx="8"/>
<text x="390" y="206" text-anchor="middle">Acme</text>
<text class="s m" x="390" y="223" text-anchor="middle">name: &quot;Acme&quot;</text>
<path class="la" d="M150,210 H330" marker-end="url(#kg2a)"/>
<text class="s" x="240" y="203" text-anchor="middle">WORKS_AT</text>
<text class="s m" x="240" y="224" text-anchor="middle">since: 2019</text>
<text class="s m" x="20" y="262">RDF: one global IRI per thing, facts split across triples.</text>
<text class="s m" x="20" y="282">Property graph: one edge holds its own key-value properties.</text>
</svg>
<figcaption>The RDF version needs extra triples to describe a relationship; the property-graph edge holds those fields directly.</figcaption>
</figure>

---

## 3. Pattern queries

A **graph pattern** is a small graph whose nodes and edges may be variables. A match maps variables to elements of the data graph so that constants match exactly and every pattern edge exists. The answers are the matches projected onto the variables the query returns. This is a **conjunctive query** with a graph-shaped body, and it is the heart of every graph query language.

### SPARQL

```sparql
PREFIX ex: <http://example.org/>
SELECT ?city WHERE {
  ex:Alice ex:worksAt ?org .
  ?org ex:locatedIn ?city .
  FILTER (?city != "Pune")
}
```

- A **basic graph pattern (BGP)** is a set of triple patterns, i.e. a conjunction.
- `OPTIONAL { ... }` is a left outer join: keep the solution even when the optional part has no match.
- `FILTER` applies an expression to a solution; `UNION` is alternation; `MINUS` removes compatible solutions.
- **Property paths** are regular expressions over edge labels: `^elt` (inverse), `elt1/elt2` (sequence), `elt1|elt2` (alternative), `elt*`, `elt+`, `elt?`. They make "reachable in one to three steps" a single pattern instead of an unbounded join.
- Aggregates (`COUNT`, `SUM`, `GROUP BY`), subqueries, and `SERVICE` (federated query across endpoints) complete the language.
- Query forms: `SELECT` returns bindings, `CONSTRUCT` returns a new RDF graph, `ASK` returns true/false, `DESCRIBE` returns an implementation-chosen description.

### Cypher and GQL

```cypher
MATCH (p:Person {name: 'Alice'})-[:WORKS_AT]->(o)-[:LOCATED_IN]->(c)
RETURN c.name
```

Cypher's patterns are ASCII art: `(node)-[edge]->(node)`. Variable-length paths (`[:KNOWS*1..3]`), shortest paths and path modes are built in. GQL standardises this family; SQL/PGQ lets an SQL query call a graph pattern as a table.

### How engines evaluate them

- Storage: triple stores keep several permutations of the triple indexes (SPO, POS, OSP) so any bound subset of `(s, p, o)` is a range scan; property-graph stores keep adjacency lists per node.
- A BGP is evaluated by joining the triple patterns. Join order and cardinality estimates decide whether the plan is fast or hopeless.
- The decision problem is hard in general: matching a BGP is a homomorphism problem, and graph homomorphism / subgraph isomorphism are NP-complete. Complexity is usually fine in practice because patterns are small and selective, but it explains why engines invest in worst-case-optimal join algorithms: they bound intermediate results by the output size rather than by the product of the relations being joined.
- `OPTIONAL`, `MINUS`, aggregates and property paths each add their own semantics and cost; negation and aggregation are where most query bugs live.
- Wikidata's Query Service exposes SPARQL over a graph with more than a hundred million items, which is the practical proof that pattern matching over open data at that scale is possible.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A query pattern with variables person, org and city joined by worksAt and locatedIn, and a result table with two matching rows after a filter.">
<defs><marker id="kg3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A pattern is a small graph with variables</text>
<rect class="bxa dash" x="30" y="50" width="100" height="30" rx="6"/>
<text class="mono" x="80" y="70" text-anchor="middle">?person</text>
<rect class="bxa dash" x="190" y="50" width="90" height="30" rx="6"/>
<text class="mono" x="235" y="70" text-anchor="middle">?org</text>
<rect class="bxa dash" x="340" y="50" width="90" height="30" rx="6"/>
<text class="mono" x="385" y="70" text-anchor="middle">?city</text>
<path class="la" d="M130,65 H190" marker-end="url(#kg3a)"/>
<text class="s" x="160" y="44" text-anchor="middle">worksAt</text>
<path class="la" d="M280,65 H340" marker-end="url(#kg3a)"/>
<text class="s" x="310" y="44" text-anchor="middle">locatedIn</text>
<text class="s m" x="250" y="100">FILTER (?city != &quot;Pune&quot;)</text>
<text class="h" x="20" y="140">Every match is one row</text>
<rect class="bx" x="30" y="156" width="400" height="30"/>
<rect class="bx" x="30" y="186" width="400" height="30"/>
<rect class="bx" x="30" y="216" width="400" height="30"/>
<path class="gr" d="M30,156 H430 M30,186 H430 M30,216 H430 M30,246 H430 M180,156 V246 M300,156 V246"/>
<text class="s mono m" x="45" y="176">?person</text>
<text class="s mono m" x="195" y="176">?org</text>
<text class="s mono m" x="315" y="176">?city</text>
<text class="s mono" x="45" y="206">Alice</text>
<text class="s mono" x="195" y="206">Acme</text>
<text class="s mono" x="315" y="206">Bengaluru</text>
<text class="s mono" x="45" y="236">Bob</text>
<text class="s mono" x="195" y="236">Beta</text>
<text class="s mono" x="315" y="236">Mysuru</text>
<text class="s m" x="20" y="278">A row survives only if every pattern edge matches.</text>
<text class="s m" x="20" y="298">SELECT keeps the variables you name;</text>
<text class="s m" x="20" y="316">CONSTRUCT turns each row into new triples.</text>
</svg>
<figcaption>Matching finds every assignment of entities to variables that makes all pattern edges true; each assignment becomes a result row.</figcaption>
</figure>

---

## 4. Knowledge graph embeddings

A KG is discrete and incomplete. **Knowledge graph embedding (KGE)** maps each entity and relation to a vector (or a more structured object) so that a scalar score `f(h, r, t)` is high for true triples and low for false ones.

The standard task is **link prediction** (KG completion): with `(h, r, ?)` or `(?, r, t)`, rank every entity and see where the true answer lands.

**Training.** For each positive triple, sample *negatives* by replacing the head or the tail (not both) with a random entity. Then optimise:

- a **margin ranking loss**: `L = Σ [γ + f(neg) − f(pos)]_+` (TransE),
- or a **logistic / binary cross-entropy** loss over positives and negatives (DistMult, ComplEx),
- with a norm or dropout regulariser, and often a constraint that entity embeddings stay on the unit sphere.

**Evaluation.** Rank the true entity among all candidates. In the **filtered** setting, other *true* triples are removed from the candidate list before ranking (they are not wrong answers, just unlisted ones); this convention was introduced with TransE. The two reported numbers are:

- **MRR** = mean of `1/rank` over test triples,
- **HITS@k** (H@k) = fraction of test triples whose true answer is in the top `k`.

**Benchmarks.** FB15k-237 and WN18RR are the cleaned versions of FB15k and WN18, with the trivially leaking inverse relations removed. Sizes, as reported in the RotatE paper:

| Dataset | Entities | Relations | Train | Valid | Test |
|---|---:|---:|---:|---:|---:|
| FB15k-237 | 14,541 | 237 | 272,115 | 17,535 | 20,466 |
| WN18RR | 40,943 | 11 | 86,835 | 3,034 | 3,134 |

**Families of models.**

| Family | Idea | Examples |
|---|---|---|
| Translation | `h + r ≈ t` | TransE, TransH, TransR |
| Bilinear / factorisation | score `hᵀ M_r t`, often diagonal | RESCAL, DistMult, ComplEx |
| Rotation / geometric | relation as rotation, box, or hyperbolic isometry | RotatE, Query2Box, BetaE, BoxE, MuRP, HAKE |
| Graph neural | encode a neighbourhood with message passing | R-GCN, GraphSAGE-style encoders |
| Rule-based | learn logical rules, then infer | Neural LP, DRUM |

Embeddings are useful beyond link prediction: they give retrieval a similarity space, give recommendation a user–item geometry, and give question answering a way to find answer entities by vector proximity instead of explicit path search.

---

## 5. TransE: the translation model

**TransE** (Bordes et al., NIPS 2013) is the "word2vec moment" of KGs. The idea is one line:

```
h + r ≈ t     for a true triple (h, r, t)
```

The energy of a triple is the distance between `h + r` and `t`, using either the L1 or L2 norm:

```
d(h, t) = || h + r − t ||_1     (or || · ||_2)
```

Training uses the margin criterion with corrupted triples:

```
L = Σ_(h,r,t) Σ_(h′,r,t′) [ γ + d(h, t) − d(h′, t′) ]_+
```

where `t′` is a random entity (or `h′` is, but not both at once), `γ > 0` is the margin, and `[x]_+ = max(0, x)`. The algorithm normalises entity embeddings every step, samples a minibatch, corrupts each triple, and takes a gradient step.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="TransE in two dimensions: head plus relation lands on the true tail, while a corrupted tail sits far away on a dashed line.">
<defs><marker id="kg4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">TransE: a relation is a translation</text>
<path class="gr" d="M40,240 H450 M40,240 V40"/>
<circle class="fa" cx="80" cy="200" r="4"/>
<text class="mono" x="80" y="222" text-anchor="middle">h</text>
<path class="la" d="M80,200 L200,130" marker-end="url(#kg4a)"/>
<text class="mono ac" x="126" y="160" text-anchor="middle">r</text>
<circle class="fo" cx="200" cy="130" r="4"/>
<text class="mono ok" x="200" y="120" text-anchor="middle">t</text>
<circle class="fw" cx="320" cy="190" r="4"/>
<text class="mono wa" x="320" y="212" text-anchor="middle">t′</text>
<path class="lw dash" d="M200,130 L320,190"/>
<text class="s ok" x="220" y="112">true tail: short distance</text>
<text class="s m" x="332" y="194">corrupted tail</text>
<text class="s m" x="20" y="266">The same h and r give exactly one point,</text>
<text class="s m" x="20" y="284">so two true tails cannot both fit.</text>
</svg>
<figcaption>h + r should land on t; training pushes corrupted tails like t′ away.</figcaption>
</figure>

**What the geometry can express.** If both `(h, r, t)` and `(t, r, h)` hold, then `h + r = t` and `t + r = h`, so `2r = 0`, `r = 0` and `h = t`. TransE therefore **cannot model symmetric relations**. It can model inversion (`r₂ ≈ −r₁`) and composition (`r₃ ≈ r₁ + r₂`), which is why it was a strong baseline on the first benchmarks. It also struggles with 1-to-N relations: for fixed `h` and `r`, every true tail must sit at the same point. The TransE paper's own FB15k analysis found 26.2% 1-to-1 relations, 22.7% 1-to-many, 28.3% many-to-1 and 22.8% many-to-many, and HITS@10 was much worse on the many side.

**Reported results** (filtered, from the paper): WN mean rank 251, HITS@10 89.2%; FB15k mean rank 125, HITS@10 47.1%. For comparison, the best non-translational baseline on FB15k was RESCAL at 44.1% HITS@10 and a mean rank of 683.

**Descendants.** TransH projects entities onto a relation-specific hyperplane, TransR learns a relation-specific space, TransD learns dynamic mappings. All keep the translation idea and fix one of its limits.

---

## 6. RotatE and ComplEx: geometry that fits more relations

### DistMult first

**DistMult** (Yang et al., ICLR 2015) is the simple bilinear model:

```
f(h, r, t) = Σ_k h_k · r_k · t_k = h · (r ⊙ t)
```

Each relation is a diagonal matrix. It is cheap and strong, but symmetric by construction: swapping `h` and `t` gives the same score. It cannot model antisymmetric relations (except by accident), inversion, or composition.

### ComplEx

**ComplEx** (Trouillon et al., ICML 2016) moves everything into the complex numbers: `h, r, t ∈ C^d`, and

```
f(h, r, t) = Re( Σ_k h_k · r_k · conj(t_k) ) = Re( ⟨ h, r, conj(t) ⟩ )
```

This is the **Hermitian dot product**, the complex analogue of the ordinary dot product. The conjugate on the object is the key: swapping `h` and `t` changes the score, so antisymmetric relations can be represented. DistMult is exactly the real special case. Space and time stay linear in the number of parameters, which made ComplEx scalable at the time. Its limit is composition: it cannot represent `r₁` followed by `r₂` as a third relation in general.

### RotatE

**RotatE** (Sun et al., ICLR 2019) makes the relation a **rotation** in the complex plane. Each relation component has unit modulus:

```
r_i = e^(i θ_i),   |r_i| = 1
t ≈ h ∘ r
d(h, t) = || h ∘ r − t ||
```

Multiplying by `r_i` rotates `h_i` by `θ_i` without changing its length. The score is the distance between the rotated head and the tail, and the paper uses the L1 norm for all distance models.

This one constraint covers the whole pattern table:

| Pattern | TransE | DistMult | ComplEx | RotatE |
|---|---|---|---|---|
| Symmetry | no | yes | yes | yes |
| Antisymmetry | yes | no | yes | yes |
| Inversion | yes | no | yes | yes |
| Composition | yes | no | no | yes |

(Copied from RotatE's Table 2, which states each model's ability to model and infer the pattern.) Intuitively: symmetry is `θ = 0` or `π`, inversion is `θ → −θ`, and composition is addition of angles.

**Self-adversarial negative sampling** is the training trick: instead of uniform corrupted triples, sample them with probability proportional to their current score, `p(neg) ∝ exp(α f(neg))`, and weight each negative in the loss. Easy negatives stop dominating the gradient.

**Results** (RotatE Table 5, filtered: MRR and H@10):

| Model | FB15k-237 MRR | FB15k-237 H@10 | WN18RR MRR | WN18RR H@10 |
|---|---:|---:|---:|---:|
| TransE | .294 | .465 | .226 | .501 |
| DistMult | .241 | .419 | .430 | .490 |
| ComplEx | .247 | .428 | .440 | .510 |
| ConvE | .325 | .501 | .430 | .520 |
| RotatE | **.338** | **.533** | **.476** | **.571** |

RotatE also reports MRR .797 on FB15k and .949 on WN18, with run-to-run variance of about ±.001 on the MRR of the four benchmarks.

**Read the numbers with care.** They are single numbers copied from one survey table (RotatE's Table 5), the filtered convention flatters models that memorise known facts, and the cleaned benchmarks were created precisely because the originals leaked. A difference of .01 MRR is a real signal; a difference of .002 may not be.

---

## 7. Knowledge-grounded generation

LLMs store knowledge in their weights. That knowledge is frozen at training time, cannot be inspected, and is sometimes simply wrong. A KG offers the opposite trade-off: explicit, updatable, attributable facts, but incomplete coverage and no fluency. Combining them is the "synergised" family in the LLM + KG roadmap (Pan et al.): *KG-enhanced LLMs*, *LLM-augmented KGs*, and systems where both play equal roles.

The local pipeline, as used by retrieval-augmented KGQA systems:

1. **Question analysis.** Find the entity mentions and the relation words in the question.
2. **Entity linking.** Map each mention to a KG node. This is a disambiguation step ("Taj Mahal, monument or musician?") and a major error source.
3. **Subgraph retrieval.** Take a neighbourhood: k-hop around the linked entities, paths constrained by relation types, or a smarter subset. G-Retriever formulates it as a Prize-Collecting Steiner Tree, HippoRAG uses personalised PageRank over the KG, and RoG first plans a relation path, then retrieves paths that follow it.
4. **Verbalisation.** Turn triples into text: `(Alice, worksAt, Acme)` becomes "Alice works at Acme". Rank and truncate to fit the context window.
5. **Generation.** Put the facts and the question in the prompt and let the LLM answer, ideally citing the triples.

The **global** variant answers questions that no single subgraph can: "what are the main themes of this corpus?" GraphRAG builds an entity/relation graph from the documents, partitions it hierarchically with the Leiden algorithm, has an LLM summarise each community, and answers by map-reduce over those summaries. LightRAG keeps two levels of retrieval (low-level entities, high-level themes). The Graph RAG survey organises the whole design space as graph-based indexing, graph-guided retrieval and graph-enhanced generation.

Concrete evidence:

- **KAPING** (Baek et al., 2023) is zero-shot: retrieve the top-K triples for the question's entities, verbalise them, prepend them to the prompt. No training, and it beats no-knowledge prompting on WebQuestionsSP and Mintaka.
- **RoG** (Luo et al., ICLR 2024) plans relation paths, retrieves grounded reasoning paths, and reports WebQSP Hits@1 85.7 / F1 70.8 and CWQ Hits@1 62.6 / F1 56.2. In the same table, ChatGPT+CoT gets 75.6 and 48.9 Hits@1 on the two datasets.
- **GraphRAG** (Edge et al., 2024) targets global sensemaking questions and is evaluated on comprehensiveness and diversity of answers against a vector-RAG baseline.
- **Freebase** background graph for WebQSP/CWQ: 88M entities, 20K relations, 126M triples, with questions up to 4 hops.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A question forks into local subgraph retrieval and global community summarisation; both feed an LLM that answers with evidence.">
<defs><marker id="kg5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="180" y="30" width="120" height="30" rx="6"/>
<text x="240" y="50" text-anchor="middle">Question</text>
<path class="la" d="M240,60 V80 H130 V100" marker-end="url(#kg5a)"/>
<path class="la" d="M240,60 V80 H350 V100" marker-end="url(#kg5a)"/>
<rect class="bx" x="40" y="100" width="180" height="50" rx="6"/>
<text x="130" y="122" text-anchor="middle">Retrieve a subgraph</text>
<text class="s m" x="130" y="140" text-anchor="middle">link, then walk k hops</text>
<rect class="bx" x="260" y="100" width="180" height="50" rx="6"/>
<text x="350" y="122" text-anchor="middle">Summarize communities</text>
<text class="s m" x="350" y="140" text-anchor="middle">communities → summaries</text>
<path class="la" d="M130,150 V170 H240 V190" marker-end="url(#kg5a)"/>
<path class="la" d="M350,150 V170 H240 V190" marker-end="url(#kg5a)"/>
<rect class="bx" x="150" y="190" width="180" height="30" rx="6"/>
<text x="240" y="210" text-anchor="middle">Prompt the LLM</text>
<path class="la" d="M240,220 V250" marker-end="url(#kg5a)"/>
<rect class="bxo" x="160" y="250" width="160" height="30" rx="6"/>
<text x="240" y="270" text-anchor="middle">Answer + evidence</text>
<text class="s m" x="20" y="306">Local path: facts you can cite back to the KG.</text>
<text class="s m" x="20" y="324">Global path: themes that no single triple holds.</text>
</svg>
<figcaption>Two retrieval styles share one generator: subgraph facts for specific questions, community summaries for corpus-wide ones.</figcaption>
</figure>

### What goes wrong

- **KG incompleteness.** The open-world assumption means an absent triple is not evidence against the answer.
- **Linking errors.** A wrong entity poisons everything downstream; always show the linked ids.
- **Retrieval noise.** More triples is not better: KAPING found that some questions have over a thousand associated triples, which crowds the context.
- **Staleness and schema drift.** The KG changes; the prompt template and the index must change with it.
- **Evaluation.** Hits@1 and F1 measure the answer entity; generation quality needs LLM-as-judge or human checks, and both are noisy. Keep a held-out set and report the judge prompt.

---

## 8. Recap

- A KG is a directed labelled multigraph with an optional schema; the schema (RDFS/OWL/SHACL) constrains what the data may say.
- RDF is a set of triples with global IRIs, blank nodes and literals; property graphs are multigraphs whose nodes and edges carry labels and key-value properties. GQL (ISO/IEC 39075:2024) standardises the latter; SPARQL standardises RDF querying.
- A pattern query is a conjunctive query drawn as a graph; matching is a homomorphism, answers are projections, and engines win by join ordering and indexes.
- KGE turns triples into geometry: TransE translates, DistMult multiplies, ComplEx conjugates, RotatE rotates. Each choice buys a set of relation patterns and loses another.
- Grounded generation retrieves a subgraph (or community summaries), verbalises it, and prompts the LLM; the KG supplies evidence, the LLM supplies language.

The next topic, 438 Neurosymbolic AI, is the natural continuation: using the KG as a hard constraint inside a neural system, and mining symbolic rules (Neural LP, DRUM) from a graph that is already there.

## Sources

- W3C, [RDF 1.1 Concepts and Abstract Syntax](https://www.w3.org/TR/rdf11-concepts/) and [RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/)
- W3C, [SPARQL 1.1 Overview](https://www.w3.org/TR/sparql11-overview/) and [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/)
- W3C, [RDF Schema 1.1](https://www.w3.org/TR/rdf-schema/), [OWL 2 Overview](https://www.w3.org/TR/owl2-overview/), [SHACL](https://www.w3.org/TR/shacl/), [Turtle](https://www.w3.org/TR/turtle/), [JSON-LD 1.1](https://www.w3.org/TR/json-ld11/)
- ISO/IEC 39075:2024 (GQL); ISO/IEC 9075-16:2023 (SQL/PGQ); [openCypher](https://opencypher.org/)
- Bordes et al., 2013, [Translating Embeddings for Modeling Multi-relational Data](https://papers.nips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf) (TransE)
- Yang et al., 2015, [Embedding Entities and Relations for Learning and Inference in Knowledge Bases](https://arxiv.org/abs/1412.6575) (DistMult)
- Trouillon et al., 2016, [Complex Embeddings for Simple Link Prediction](https://arxiv.org/abs/1606.06357) (ComplEx)
- Sun et al., 2019, [RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space](https://arxiv.org/abs/1902.10197)
- Dettmers et al., 2018, [Convolutional 2D Knowledge Graph Embeddings](https://arxiv.org/abs/1707.01476) (ConvE, WN18RR)
- Schlichtkrull et al., 2018, [Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103) (R-GCN)
- Hogan et al., 2020, [Knowledge Graphs survey](https://arxiv.org/abs/2003.02320); Ji et al., 2021, [A Survey on Knowledge Graphs](https://arxiv.org/abs/2002.00388)
- Angles et al., 2017, [Foundations of Modern Query Languages for Graph Databases](https://arxiv.org/abs/1610.06264)
- Ren et al., 2020, [Query2box](https://arxiv.org/abs/2002.05969); Ren & Leskovec, 2020, [Beta Embeddings](https://arxiv.org/abs/2010.11465); Abboud et al., 2020, [BoxE](https://arxiv.org/abs/2007.06267)
- Yang et al., 2017, [Neural Logic Programming](https://arxiv.org/abs/1702.08367); Sadeghian et al., 2019, [DRUM](https://arxiv.org/abs/1911.00055)
- Baek et al., 2023, [KAPING](https://arxiv.org/abs/2306.04136)
- Luo et al., 2024, [Reasoning on Graphs (RoG)](https://arxiv.org/abs/2310.01061)
- He et al., 2024, [G-Retriever](https://arxiv.org/abs/2402.07630)
- Edge et al., 2024, [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)
- Gutiérrez et al., 2024, [HippoRAG](https://arxiv.org/abs/2405.14831); Guo et al., 2024, [LightRAG](https://arxiv.org/abs/2410.05779)
- Peng et al., 2024, [Graph Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2408.08921)
- Pan et al., 2024, [Unifying Large Language Models and Knowledge Graphs: A Roadmap](https://arxiv.org/abs/2306.08302); Gao et al., 2023, [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997)
- Google, 2012, [Introducing the Knowledge Graph](https://blog.google/products/search/introducing-knowledge-graph-things-not/)
- Wikidata [statistics](https://www.wikidata.org/wiki/Special:Statistics) and [Help:Statements](https://www.wikidata.org/wiki/Help:Statements)
