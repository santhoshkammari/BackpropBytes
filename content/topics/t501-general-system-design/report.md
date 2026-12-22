# General system design

**Part:** 12 MLOps · System Design & Optimization
**Status:** done

## What it is

System design is the discipline of arranging a few boring resources — compute, storage, network and time — so a product still answers correctly when it is popular, when a machine dies, and when the data no longer fits on one box. It is not a list of technologies. It is a way of turning a vague request ("make the app faster") into requirements, an estimate, an architecture, and a short list of decisions with reasons.

The MLOps part puts this topic just before "The interview" because that is where it is used: an ML system design question is a general system design question with a model bolted in. The model is the part everyone wants to discuss; the system around it is the part that decides whether anyone ever sees a prediction. The repo's long read on [ML System Design](../../book/ch15/01-ml-system-design.md) makes the same point with a restaurant: the chef matters, but the restaurant around the chef decides whether anyone eats.

The one subtopic listed under this topic in the syllabus is the topic itself, so these notes cover the general (non-ML-specific) foundations in full: the method, the numbers, the building blocks, the failure modes, and a handful of whiteboard designs. The ML-specific layer is at the end, and in [ML system design path](../t500-ml-system-design-path/report.md) when that page exists.

## The method: four steps, then a conversation about trade-offs

Every design question, in an interview or a real review, follows the same loop. Interviewers and senior engineers judge the loop, not the final box diagram, because the diagram is a snapshot of decisions that will change.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="The design loop: clarify requirements, estimate scale, sketch a high-level design, deep dive on the hardest parts, then state trade-offs. Each step feeds the next, and bottlenecks send you back to the design.">
<defs><marker id="t501a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t501b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">The loop, not the diagram</text>
<rect class="bxa" x="14" y="36" width="330" height="42" rx="6"/>
<text x="179" y="54" text-anchor="middle">1. Clarify requirements</text>
<text class="s m" x="179" y="70" text-anchor="middle">who, what, how many, how fast, what if wrong</text>
<path class="la" d="M179,78 V102" marker-end="url(#t501a)"/>
<rect class="bxa" x="14" y="104" width="330" height="42" rx="6"/>
<text x="179" y="122" text-anchor="middle">2. Estimate scale</text>
<text class="s m" x="179" y="138" text-anchor="middle">QPS, storage, bandwidth, in-flight, cost</text>
<path class="la" d="M179,146 V170" marker-end="url(#t501a)"/>
<rect class="bxa" x="14" y="172" width="330" height="42" rx="6"/>
<text x="179" y="190" text-anchor="middle">3. High-level design</text>
<text class="s m" x="179" y="206" text-anchor="middle">client, edge, service, data, async work</text>
<path class="la" d="M179,214 V238" marker-end="url(#t501a)"/>
<rect class="bxa" x="14" y="240" width="330" height="42" rx="6"/>
<text x="179" y="258" text-anchor="middle">4. Deep dive</text>
<text class="s m" x="179" y="274" text-anchor="middle">the one or two parts that are actually hard</text>
<path class="la" d="M179,282 V306" marker-end="url(#t501a)"/>
<rect class="bxo" x="14" y="308" width="330" height="42" rx="6"/>
<text x="179" y="326" text-anchor="middle">5. Trade-offs and wrap-up</text>
<text class="s m" x="179" y="342" text-anchor="middle">what you chose, what it costs, what you would measure</text>
<path class="lw dash" d="M344,328 H362 V57 H346" marker-end="url(#t501b)"/>
<text class="s wa" x="370" y="196">a bottleneck</text>
<text class="s wa" x="370" y="212">sends you back</text>
<text class="s m" x="370" y="228">(usually step 3)</text>
</svg>
<figcaption>Requirements and estimates constrain the sketch; the deep dive finds the bottleneck that forces a redesign, and the trade-offs close the loop.</figcaption>
</figure>

### 1. Requirements: functional and non-functional

Functional requirements are what the system does: shorten a URL, show a feed, send a message. Non-functional requirements are how well: scale, latency, availability, durability, consistency, cost, security, compliance. The non-functional ones decide the architecture, so ask for numbers and write them down.

The checklist that works in almost any interview:

- **Who uses it and how?** Users, devices, tenants, internal services. A read-heavy consumer app and a write-heavy ledger have nothing in common.
- **What is the scale?** DAU/MAU, requests per user per day, data per item, retention. "Millions" is not an answer; pick a number and say it.
- **What is the latency target?** p50 is marketing; p99 is the design. Interactive is tens to hundreds of ms; a nightly batch is hours.
- **What is the availability target?** 99.9% and 99.999% are different systems and different budgets.
- **What consistency does the product actually need?** A balance must be exact. A like counter can lag. A feed can be a few seconds stale. Most of a system is eventual; a small core is not.
- **What happens when it is wrong?** Wrong recommendation is annoying; wrong payment is not. The severity of a mistake sets where humans, thresholds and checks go.
- **What is out of scope?** Saying it keeps the design small.

Requirements are also where you separate the core path from the side paths. The core is the one you design carefully; search, admin tools, analytics and notifications are usually "later, with the same skeleton".

### 2. Estimation: thirty seconds of arithmetic

Back-of-the-envelope math is not about being right. It is about knowing which of your boxes will be the problem. Three conversions carry most of it:

- 1 day ≈ 86,400 s ≈ **10^5 s**. So average QPS = daily actions ÷ 10^5, and a peak factor of 2–3 (sometimes 10 for events) turns it into peak QPS.
- 1 million = 10^6, 1 billion = 10^9. Keep powers of ten and don't fuss over the second digit.
- Storage = items/day × bytes/item × retention days × replication factor. Bandwidth = QPS × bytes/request. In-flight requests = QPS × latency (Little's law).

Worked micro-example, a text feed with 200M daily users, 2 posts and 100 reads each: writes = 400M/day ÷ 10^5 ≈ 4,000/s (peak ~12,000); reads = 20B/day ≈ 230,000/s (peak ~600,000). Storage of 300-byte posts = 120 GB/day, about 44 TB/year before replication. Media at 10% × 1 MB = 20 TB/day, which is 50× the text and belongs in object storage, not a database. By the time you finish the arithmetic you already know: read path needs cache, media needs object storage and a CDN, writes are easy. That is the entire point of the step. See [bytebytego's estimation notes](https://bytebytego.com/courses/system-design-interview/back-of-the-envelope-estimation) for the canonical Twitter example.

### 3. High-level design

Sketch the boxes before opening any database manual:

1. **Client** (web, mobile, another service).
2. **Edge**: DNS, CDN, TLS termination, WAF, load balancer.
3. **API layer**: gateway (auth, rate limit, routing) and stateless services.
4. **Data layer**: the primary store, caches, search/index, object storage, and a queue for work that can be slow.
5. **Async workers**: anything that does not need to happen inside the request (emails, thumbnails, training, indexing).
6. **Cross-cutting**: identity, observability, config, secrets, deployment.

Then draw one arrow per interaction and label it with the protocol (HTTP, gRPC, SQL, publish/subscribe) and roughly what flows (JSON, rows, events). A box with no arrow into it is a bug in the diagram.

### 4. Deep dive

Pick the one or two components that are hard, and go deep. Usually it is the data model and the hot path: how the key is chosen, what one row looks like, how a read is served at p99, what happens at 10× traffic, what happens when the primary dies. Interviewers steer you there on purpose. Do not spend the deep dive on the easy CRUD service.

### 5. Trade-offs and wrap-up

Say what you chose, what you gave up, what you would measure, and what you would change at 10× scale. "I chose a single Postgres primary with read replicas because the write rate is 2K/s and correctness matters; at 10× I would shard by user_id and move the feed to a fan-out service" is a better ending than a perfect-looking diagram with no reasoning.

## The numbers to carry in your head

### Latency: the ladder every engineer should know

Computers are not uniformly fast. Roughly, from the classic Jeff Dean table ([the widely copied 2012 version](https://gist.github.com/jboner/2841832), [Google SRE's rule of thumb](https://sre.google/static/pdf/rule-of-thumb-latency-numbers-letter.pdf)):

| Operation | Time |
| --- | --- |
| L1 cache reference | ~1 ns |
| Main memory reference | ~100 ns |
| Compress 1 KB | ~1–3 µs |
| Read 4 KB randomly from SSD | ~16–150 µs |
| Round trip inside one datacenter | ~500 µs |
| Read 1 MB sequentially from SSD | ~1 ms |
| Disk seek (HDD) | ~10 ms |
| Packet round trip California ↔ Netherlands | ~150 ms |

The exact digits change with hardware; the **orders of magnitude** do not. Memory is ~100 ns, SSD random read is tens to hundreds of µs, a datacenter round trip is hundreds of µs, a disk seek is milliseconds, and the planet is ~150 ms round trip. Every design decision follows from those gaps: that's why you cache in memory, why you batch disk writes, why you avoid three cross-region calls inside one request, and why "just add a network hop" is a real cost.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A latency ladder on a log scale: L1 cache about 1 nanosecond, main memory about 100 nanoseconds, SSD random read tens of microseconds, datacenter round trip about 500 microseconds, disk seek about 10 milliseconds, California to Netherlands round trip about 150 milliseconds.">
<text class="h" x="14" y="22">Latency ladder (log scale, orders of magnitude)</text>
<text class="s m" x="14" y="40">1 ns</text><text class="s m" x="120" y="40">1 µs</text><text class="s m" x="226" y="40">1 ms</text><text class="s m" x="332" y="40">1 s</text>
<line class="gr" x1="14" y1="50" x2="466" y2="50"/>
<line class="gr dash" x1="14" y1="46" x2="14" y2="210"/><line class="gr dash" x1="120" y1="46" x2="120" y2="210"/><line class="gr dash" x1="226" y1="46" x2="226" y2="210"/><line class="gr dash" x1="332" y1="46" x2="332" y2="210"/>
<text x="14" y="76">L1 cache</text>
<rect class="fo" x="14" y="82" width="14" height="16"/>
<text class="s m" x="36" y="95">~1 ns</text>
<text x="14" y="120">Main memory</text>
<rect class="fo" x="14" y="126" width="36" height="16"/>
<text class="s m" x="58" y="139">~100 ns</text>
<text x="14" y="164">SSD random read</text>
<rect class="fa" x="14" y="170" width="92" height="16"/>
<text class="s m" x="114" y="183">~16–150 µs</text>
<text x="210" y="76">Datacenter round trip</text>
<rect class="fa" x="210" y="82" width="118" height="16"/>
<text class="s m" x="336" y="95">~500 µs</text>
<text x="210" y="120">Disk seek</text>
<rect class="fw" x="210" y="126" width="156" height="16"/>
<text class="s m" x="374" y="139">~10 ms</text>
<text x="210" y="164">CA ↔ Netherlands</text>
<rect class="fw" x="210" y="170" width="196" height="16"/>
<text class="s m" x="414" y="183">~150 ms</text>
<text class="s m" x="14" y="230">Each step is roughly 100–1000× the one above. That gap is why caches, batching and</text>
<text class="s m" x="14" y="246">locality dominate performance work.</text>
</svg>
<figcaption>Memory is nanoseconds, disks are milliseconds, and the globe is 150 ms; designs live or die on how many of each they stack per request.</figcaption>
</figure>

### Availability: the nines table

Availability is the fraction of time a service is usable. The useful part is the downtime each nine allows:

| Availability | Downtime per year | Downtime per 30 days |
| --- | --- | --- |
| 99% (two nines) | ~3.65 days | ~7.2 hours |
| 99.9% (three nines) | ~8.76 hours | ~43.2 minutes |
| 99.99% (four nines) | ~52.6 minutes | ~4.3 minutes |
| 99.999% (five nines) | ~5.26 minutes | ~26 seconds |

Source: [AWS Well-Architected](https://docs.aws.amazon.com/wellarchitected/latest/framework/rel-availability-and-recovery-objectives.html), [Better Stack's table](https://betterstack.com/community/guides/incident-management/availability-table/). Each extra nine is 10× the cost, which is why nobody promises five nines for a free product.

Two arithmetic facts do most of the work in reviews:

- **Dependencies multiply.** Three sequential services at 99.9% each give 0.999³ ≈ 99.7% (about 26 hours of downtime a year), not 99.9%. Add a database and a queue and the number gets worse. This is why synchronous chains are shortened and why fallbacks exist.
- **Independent replicas add nines.** Two replicas that each fail 1% of the time, in parallel, fail together 0.01% of the time: 1 − (1 − 0.01)² = 99.99%. Redundancy works only when failures are independent; two replicas in the same rack are not.

Availability is not durability. S3 Standard is designed for 99.99% availability but 99.999999999% (eleven nines) durability: you might not be able to read an object for a while, but it is not going to disappear. Say which one you mean.

### Estimation formulas

```
QPS       = DAU × actions/day ÷ 86,400          (peak = QPS × 2–3)
storage   = items/day × bytes/item × days × replicas
bandwidth = QPS × bytes/response
in flight = QPS × latency          (Little's law)
servers   = peak QPS ÷ QPS per server × headroom (1.5–2)
```

Powers of two for memory: 2^10 = 1 thousand, 2^20 = 1 million, 2^30 = 1 billion, 2^40 = 1 trillion, 2^50 = 1 quadrillion. A "100 GB" dataset is 100 × 10^9 bytes on disk and about 93 GiB in RAM; the difference matters when you size a machine.

### Queueing: why 80% utilization is already late

A server is a queue. Arrival rate λ, service rate μ, utilization ρ = λ/μ. Little's law says the average number in the system L = λW, where W is time in system. For a simple single-server queue, L = ρ/(1−ρ), so with 1 s of service time:

| Utilization ρ | Mean time in system W |
| --- | --- |
| 50% | 2 s |
| 80% | 5 s |
| 90% | 10 s |
| 95% | 20 s |

The last row is the trap: a fleet at 95% utilization doubles its latency from a small traffic increase, and at 100% the queue is unbounded. Capacity planning keeps headroom (often 50–70%) precisely so that a lost node or a traffic spike does not push the fleet over the cliff. This is also why autoscaling reacts too late: by the time CPU is high, the queue is already long.

## The reference architecture

Almost every web service you will design is a variation of one picture.

<figure class="dg">
<svg viewBox="0 0 490 400" role="img" aria-label="A request path: client to DNS, CDN edge, load balancer, API gateway, a pool of stateless services. Services read through a cache to a primary database with read replicas, publish to a queue whose workers write to object storage, and emit metrics, logs and traces.">
<defs><marker id="t501c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t501d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">One request, end to end</text>
<rect class="bx" x="14" y="36" width="82" height="36" rx="5"/><text x="55" y="59" text-anchor="middle">client</text>
<path class="la" d="M96,54 H118" marker-end="url(#t501c)"/>
<rect class="bx" x="120" y="36" width="82" height="36" rx="5"/><text x="161" y="59" text-anchor="middle">DNS</text>
<path class="la" d="M202,54 H224" marker-end="url(#t501c)"/>
<rect class="bxa" x="226" y="36" width="100" height="36" rx="5"/><text x="276" y="59" text-anchor="middle">CDN edge</text>
<path class="la" d="M326,54 H348" marker-end="url(#t501c)"/>
<rect class="bxa" x="350" y="36" width="126" height="36" rx="5"/><text x="413" y="59" text-anchor="middle">load balancer</text>
<path class="la" d="M413,72 V96" marker-end="url(#t501c)"/>
<rect class="bxa" x="330" y="98" width="146" height="36" rx="5"/><text x="403" y="121" text-anchor="middle">API gateway</text>
<path class="la" d="M330,116 H296" marker-end="url(#t501c)"/>
<rect class="bxa" x="118" y="98" width="176" height="36" rx="5"/><text x="206" y="121" text-anchor="middle">stateless services × N</text>
<path class="la" d="M150,134 V160" marker-end="url(#t501c)"/>
<path class="la" d="M250,134 V160" marker-end="url(#t501c)"/>
<rect class="bxo" x="14" y="162" width="150" height="40" rx="5"/><text x="89" y="187" text-anchor="middle">cache (Redis)</text>
<rect class="bx" x="176" y="162" width="164" height="40" rx="5"/><text x="258" y="180" text-anchor="middle">primary database</text><text class="s m" x="258" y="196" text-anchor="middle">+ read replicas</text>
<rect class="bxa" x="352" y="162" width="124" height="40" rx="5"/><text x="414" y="187" text-anchor="middle">queue</text>
<path class="la" d="M120,202 V226" marker-end="url(#t501c)"/>
<path class="la" d="M89,202 V226" marker-end="url(#t501c)"/>
<rect class="bx" x="14" y="228" width="150" height="40" rx="5"/><text x="89" y="253" text-anchor="middle">read replica</text>
<rect class="bxa" x="176" y="228" width="164" height="40" rx="5"/><text x="258" y="253" text-anchor="middle">workers × N</text>
<path class="la" d="M340,248 H372" marker-end="url(#t501c)"/>
<rect class="bx" x="374" y="228" width="102" height="40" rx="5"/><text x="425" y="253" text-anchor="middle">object store</text>
<line class="gr" x1="14" y1="292" x2="476" y2="292"/>
<text class="h" x="14" y="314">Cross-cutting</text>
<rect class="bx" x="14" y="326" width="104" height="30" rx="5"/><text class="s" x="66" y="346" text-anchor="middle">metrics</text>
<rect class="bx" x="126" y="326" width="104" height="30" rx="5"/><text class="s" x="178" y="346" text-anchor="middle">logs</text>
<rect class="bx" x="238" y="326" width="104" height="30" rx="5"/><text class="s" x="290" y="346" text-anchor="middle">traces</text>
<rect class="bx" x="350" y="326" width="126" height="30" rx="5"/><text class="s" x="413" y="346" text-anchor="middle">config + secrets</text>
<text class="s m" x="14" y="384">Cache in front of the database; queue for work that can be slow; replicas for reads.</text>
</svg>
<figcaption>The standard request path and its side paths. Most designs change one box here, not the shape.</figcaption>
</figure>

Read it as four planes:

- **Edge**: DNS answers "which address", CDN answers "which nearby cache", the load balancer answers "which machine", the gateway answers "who are you, may you, and how often".
- **Service**: stateless processes that can be killed and restarted at any time. State lives in the data plane. This is the single most important rule for horizontal scaling, and it is factor VI of the [Twelve-Factor App](https://12factor.net/processes).
- **Data**: the source of truth (an OLTP database), caches, search indexes, object storage, a warehouse for analytics. Each copy of the data exists for a reason: speed, scale, query shape or durability.
- **Async and ops**: a queue for work that can happen later, workers for it, and metrics/logs/traces so that "it is slow" becomes "the p99 of the ranking call is 800 ms because the replica is behind".

## Scaling

### Vertical first, horizontal when you must

Scale up = a bigger machine. It is simple, has no distributed-systems tax, and is often enough: a 64-core, 512 GB box runs a lot of product. It ends at the largest machine you can buy and at a single point of failure.

Scale out = more machines. It is unbounded and fault-isolated but turns every shared thing into a problem: sessions, counters, locks, joins, ordering. The usual path is vertical until it hurts, then horizontal for the tier that hurts (usually reads first, then writes).

### Make the service stateless, then replicate

A service is stateless if any instance can serve any request. Then a load balancer can spread traffic, autoscaling can add copies, and a crashed instance is replaced without a user noticing. Push state into backing services: sessions into Redis or a signed cookie, uploads into object storage, jobs into a queue.

### Read replicas, then shards

The first scaling move for a read-heavy system is a read replica: one primary takes writes, followers replay its log and serve reads. That buys read capacity and a failover target, at the cost of **replication lag** and the anomalies it causes:

- **Read-your-writes**: a user posts a comment and does not see it. Fix by routing that user's reads to the primary briefly, or by remembering the write's log position.
- **Monotonic reads**: a refresh hits a more stale replica and an item disappears. Fix by pinning a session to one replica.
- **Consistent prefix**: a reply shows before the question. Fix by keeping causally related writes in one partition.

When writes no longer fit one primary, **shard** (partition) the data: choose a shard key, hash or range it, and each shard owns a slice. Every choice has a consequence:

| Strategy | Good at | Bad at |
| --- | --- | --- |
| Range (A–F, by date) | range scans, easy splits | sequential keys send all writes to the last shard |
| Hash | even spread, even for sequential keys | range queries fan out to every shard; `hash % N` reshuffles when N changes |
| Directory | any placement, per-tenant isolation | the directory is a critical, must-be-fast service |
| Geographic | locality and data residency | uneven regions, users who move |

### Consistent hashing

Plain `hash(key) % N` remaps almost every key when N changes, which empties every cache at once. Consistent hashing maps keys and nodes onto the same ring and assigns a key to the next node clockwise ([Karger et al., STOC 1997](https://dl.acm.org/doi/10.1145/258533.258660)). Adding or removing a node moves only about K/N keys, the ones on the arcs adjacent to that node. One point per node gives poor balance, so each physical node gets many **virtual nodes** (vnodes); the expected share is proportional to the token count. Dynamo used exactly this for partitioning, with N replicas walking the ring for durability ([DeCandia et al., SOSP 2007](https://cdn.amazon.science/ac/1d/eb50c4064c538c8ac440ce6a1d91/dynamo-amazons-highly-available-key-value-store.pdf)).

Hash spreads **keys**, not **traffic**. A celebrity's post, a viral product or one giant tenant is a single hot key on a single shard no matter how good the hash is. Remedies: cache the hot reads; split the hot key with a suffix (`likes:post9#0` … `#7`) and sum on read; or pin the hot tenant to its own shard. Splitting a key trades write capacity for read amplification.

### The scaling ceiling

More copies do not scale linearly. Amdahl's law with a serial fraction α gives speedup N/(1+α(N−1)), which flattens at 1/α. Gunther's Universal Scalability Law adds a coherency term for the pairwise cost of keeping copies consistent ([Gunther's paper](https://arxiv.org/html/0808.1431)):

```
C(N) = N / (1 + α(N−1) + βN(N−1))
```

With β > 0 the curve peaks at sqrt((1−α)/β) and then goes *down*: adding more copies makes the system slower because they spend all their time coordinating. This is not a theoretical curiosity; it is why lock-heavy services, shared databases and chatty microservice meshes stop improving and then regress. The fix is to reduce contention (partition, batch, avoid shared locks) and coherency (avoid shared mutable state, reduce chatter), not to add nodes.

## Caching

A cache is a bet that the same answer will be asked again before it changes. It trades freshness and memory for latency and database load.

### Layers

- **Client / browser**: HTTP cache headers (`Cache-Control`, `ETag`), local storage.
- **CDN**: cached at the edge, close to the user. Speeds up bytes and offloads the origin.
- **Service memory**: an in-process LRU for very hot small objects; fastest, per-instance, dies with the process.
- **Distributed cache**: Redis/Memcached shared by all instances; a few hundred µs away.
- **Database**: buffer pool, materialized views, read replicas.

### Patterns

<figure class="dg">
<svg viewBox="0 0 470 330" role="img" aria-label="Cache-aside read: the app asks the cache; a hit returns, a miss reads the database and fills the cache. Write: the app writes the database and deletes the cache key. Write-through writes both; write-behind writes the cache and flushes later.">
<defs><marker id="t501e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t501f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t501g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Read path (cache-aside)</text>
<rect class="bxa" x="14" y="32" width="92" height="34" rx="5"/><text x="60" y="54" text-anchor="middle">app</text>
<path class="la" d="M106,49 H140" marker-end="url(#t501e)"/>
<rect class="bxo" x="142" y="32" width="110" height="34" rx="5"/><text x="197" y="54" text-anchor="middle">cache</text>
<path class="lo" d="M252,49 H286" marker-end="url(#t501e)"/>
<rect class="bx" x="288" y="32" width="86" height="34" rx="5"/><text x="331" y="54" text-anchor="middle">hit: return</text>
<path class="la" d="M197,66 V92" marker-end="url(#t501e)"/>
<text class="s wa" x="204" y="84">miss</text>
<rect class="bx" x="142" y="94" width="110" height="34" rx="5"/><text x="197" y="116" text-anchor="middle">database</text>
<path class="la" d="M252,111 H330 V68" marker-end="url(#t501e)"/>
<text class="s m" x="336" y="96">fill cache</text>
<text class="h" x="14" y="164">Write path</text>
<rect class="bxa" x="14" y="176" width="92" height="34" rx="5"/><text x="60" y="198" text-anchor="middle">app</text>
<path class="la" d="M106,193 H140" marker-end="url(#t501f)"/>
<rect class="bx" x="142" y="176" width="110" height="34" rx="5"/><text x="197" y="198" text-anchor="middle">database</text>
<path class="la" d="M252,193 H286" marker-end="url(#t501f)"/>
<rect class="bxo" x="288" y="176" width="120" height="34" rx="5"/><text class="s" x="348" y="198" text-anchor="middle">delete cache key</text>
<text class="h" x="14" y="242">Other write policies</text>
<text class="s" x="14" y="264">write-through: write cache and database together (fresh, slower)</text>
<text class="s" x="14" y="284">write-behind: write cache, flush database later (fast, can lose data)</text>
<text class="s wa" x="14" y="312">Cache-aside race: a stale read can refill the key after a write deletes it.</text>
</svg>
<figcaption>Cache-aside is the default: read through the cache, write the database and invalidate. Write-through and write-behind are the alternatives.</figcaption>
</figure>

- **Cache-aside (lazy loading)**: app checks cache, on miss loads from DB and fills. Writes go to the DB and delete the key. The default: simple, and a cache outage degrades to slow rather than broken. Race: reader misses, writer commits and deletes, reader then fills the old value. Mitigate with short TTLs or versioned keys.
- **Read-through**: same, but the cache library owns the loader. Less code in the app, more magic in the cache.
- **Write-through**: write cache and DB together. Fresh, durable, but every write pays both.
- **Write-behind**: write cache and flush to DB later. Fast, absorbs bursts, can lose acknowledged writes when the cache dies. Only for data you can lose.

### Eviction, TTL and stampedes

When the cache is full it must evict: **LRU** (least recently used) fits the common skew, **LFU** keeps persistently hot items, **TTL** bounds staleness and is the safety net for every invalidation bug. Add jitter to TTLs so a million keys do not expire in the same second.

A **cache stampede** (thundering herd) is one hot key expiring while thousands of requests miss at once and all hammer the database. Fixes, cheapest first: request coalescing/singleflight within a process; a short distributed lock (`SET key token NX PX 5000`) for the expensive load across instances; serve stale while refreshing; and probabilistic early refresh before the TTL.

### Hit ratio math

If the hit ratio is h, the average read cost is h × cache + (1−h) × database. At 100 µs cache and 10 ms database, h = 0.9 gives 1.09 ms and h = 0.99 gives 0.2 ms. The last 9 points of hit ratio cut the database load by 10×; that is why sizing the cache to the *working set*, not the whole dataset, is the design question.

## Storage and data models

### Pick the store by access pattern

| Need | Store | Why |
| --- | --- | --- |
| Transactions, joins, constraints | relational (PostgreSQL, MySQL) | ACID + SQL + secondary indexes |
| Point lookups at huge scale | key-value (DynamoDB, Redis, Cassandra) | partition key → value, easy horizontal scale |
| Flexible nested documents | document (MongoDB) | one aggregate per document |
| Very wide sparse rows | wide-column (Bigtable, HBase, Cassandra) | sorted row keys, column families |
| Full-text relevance | inverted index (OpenSearch, Elasticsearch) | term → documents |
| Similarity | vector index (FAISS, pgvector, Milvus) | ANN over embeddings |
| Time series | TSDB (Prometheus, Timescale) | append-only + time-window queries |
| Analytics over everything | warehouse/lakehouse (BigQuery, Snowflake, Iceberg) | columnar scans, separation of compute and storage |
| Blobs, backups, media | object storage (S3, GCS) | cheap, durable, HTTP-addressable |

Two rules: choose by the query you will run most, and expect to use several stores at once (polyglot persistence is normal; deriving the same fact in three places is not).

### B-tree vs LSM

Two families dominate how a database actually writes:

- **B-tree** (PostgreSQL, MySQL InnoDB, SQLite): update pages in place, keep the index balanced. Read-optimized: one descent, few page reads, great range scans. Writes pay random I/O and page splits.
- **Log-structured merge tree** (RocksDB, LevelDB, Cassandra, HBase, Bigtable): buffer writes in memory, flush sorted files, merge them in the background (compaction). Write-optimized: sequential I/O only. Reads must check several files (Bloom filters help), and compaction costs write amplification and latency spikes.

The trade is the **RUM conjecture**: you cannot simultaneously minimize read amplification, update (write) amplification and memory (space) amplification. Choose which one your workload can least afford. Write-heavy ingestion favors LSM; read-heavy point queries and range scans favor B-tree; both are fine for most products.

### Indexes

An index is a second copy of some columns, sorted, with a pointer to the row. It turns O(n) scans into O(log n) lookups and range scans, and it costs space plus a write on every insert/update. Rules: index the columns in your `WHERE`/`ORDER BY`; prefer composite indexes matching the query order; beware low-selectivity indexes; every index is a tax on the write path. An index is also the answer to "why is this query slow" more often than any tuning trick.

### Replication

Leader–follower is the default: one writer, many readers, each replica replays the log.

| Mode | Acknowledge after | On leader failure | Cost |
| --- | --- | --- | --- |
| asynchronous | leader's write | last writes can be lost | lowest latency |
| semi-synchronous | one follower | usually no loss | one round trip |
| synchronous/quorum | a majority | no acknowledged loss | writes stall if quorum is unavailable |

Failover needs failure detection, a safe choice of new leader (the one with the most advanced log), and **fencing** of the old leader so it cannot keep accepting writes as a zombie. Split brain is how "high availability" turns into two divergent databases.

### Partitioning

Already covered under sharding; the storage-specific addition is that replication and partitioning compose: each partition has its own leader and followers. That is Dynamo/Cassandra (leaderless, quorum), Spanner (Paxos per tablet) and Postgres-with-Citus (per-shard primary). More partitions = more parallelism and more operational surface.

## Consistency and availability

### CAP and PACELC

CAP says that during a network **partition**, a replicated store cannot be both **consistent** (linearizable, every read sees the latest write) and **available** (every request gets a response). Brewer proposed it; Gilbert and Lynch proved it ([2002](https://www.cs.princeton.edu/courses/archive/spr22/cos418/papers/cap.pdf)). The practical version: when the network splits, choose to reject some requests (CP) or answer with possibly stale/divergent data (AP).

CAP is often abused, because partitions are rare and the tradeoff is daily. **PACELC** (Abadi, 2012) extends it: if **P**artition, choose **A** or **C**; **E**lse (normal operation), choose **L**atency or **C**onsistency ([paper](https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf)). That is the real dial: a strongly consistent cross-region write pays a round trip on every request; an eventually consistent one does not.

### Consistency models, from strongest to weakest

- **Linearizable / strict serializable**: every operation appears atomic at one point in real time. Spanner tries to deliver this globally; it needs TrueTime, an interval bounded by GPS and atomic clocks, plus a commit-wait so a timestamp is guaranteed to be in the past before acknowledging ([Corbett et al., OSDI 2012](https://www.usenix.org/system/files/conference/osdi12/osdi12-final-16.pdf)). The TrueTime interval is usually under a millisecond but sometimes 10+ ms, and that uncertainty is time on the write path.
- **Serializable**: same result as some serial order, not necessarily real-time order.
- **Snapshot / repeatable read**: a transaction sees one frozen snapshot.
- **Causal**: cause before effect, no unrelated ordering.
- **Read-your-writes, monotonic reads**: session guarantees, usually fixed with routing.
- **Eventual**: replicas converge given no new writes. The default in caches, DNS and cross-region replicas.

Choose per feature, not per company: the balance core is linearizable; the feed is eventual; the analytics table is a day stale and nobody cares.

### Quorums

With N replicas, a write acknowledged by W and a read contacting R nodes is guaranteed to see the latest write if **R + W > N**, because the read and write sets must overlap. N=3, W=2, R=2 is the usual choice: one node may fail and reads still see the write. Note the small print: this gives overlap, not linearizability. Concurrent writes still need versioning (Dynamo's vector clocks) and reconciliation, and a "sloppy quorum" with hinted handoff may write to nodes outside the preference list. W=1 is fast and risky; W=N is durable and stalls on any failure.

### ACID, MVCC and isolation

A transaction is atomic (all or nothing), consistent (constraints hold), isolated (concurrent transactions do not corrupt each other) and durable (survives a crash). The weakest letter is isolation, because databases offer levels. PostgreSQL's MVCC keeps row versions and shows each transaction a snapshot: the default **read committed** gives each statement a fresh snapshot (no dirty reads, but non-repeatable reads and phantoms are possible); **repeatable read** freezes one snapshot for the transaction; **serializable** additionally detects write skew and aborts one transaction ([PostgreSQL docs](https://www.postgresql.org/docs/current/transaction-iso.html)). Know the anomalies: lost update, write skew, phantom. Most application bugs are read-modify-write races at read committed, fixed by `SELECT ... FOR UPDATE`, an atomic `UPDATE ... WHERE`, or a unique constraint.

### Distributed transactions

Across services there is no free ACID. Options:

- **Two-phase commit (2PC)**: prepare then commit, coordinated. Strong, but the coordinator is a single point of blocking: if it dies after prepare, participants hold locks and wait.
- **Saga**: a sequence of local transactions, each with a compensating action. No global lock, but no isolation either: intermediate states are visible, so the business must tolerate them (Garcia-Molina & Salem, 1987; [microservices.io](https://microservices.io/patterns/data/saga.html)).
- **Transactional outbox**: write the business row and the event in one local transaction, then a relay publishes the event. Kills the "committed but never published" hole ([microservices.io](https://microservices.io/patterns/data/transactional-outbox.html)).
- **Idempotency keys**: the client sends a unique key; the server stores the result and replays it on retry ([Stripe](https://docs.stripe.com/api/idempotent_requests)). This is how you get "exactly once" in practice: at-least-once delivery plus a deduplicating consumer.

## Messaging and asynchronous work

A queue decouples the request from the work. The request enqueues and returns; a worker does the slow part later, and can be scaled, retried or drained independently.

Two shapes matter:

- **Task queue** (SQS, RabbitMQ): a message is delivered to one worker, processed, deleted. SQS standard queues are at-least-once; a message can reappear after the **visibility timeout** (default 30 s) if the worker did not delete it in time ([AWS docs](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html)). Therefore consumers must be idempotent, and poison messages go to a **dead-letter queue** after N attempts.
- **Event log** (Kafka, Kinesis): an append-only, ordered, partitioned log. Consumers track an offset; many consumer groups can read the same events independently. Kafka guarantees order within a partition, not across them, and defaults to at-least-once. Producer idempotence (since 0.11) and transactions give exactly-once *within Kafka's read-process-write path*, but a side effect in an external database still needs idempotence ([Kafka design](https://kafka.apache.org/44/design/design/)).

Design rules: make every consumer idempotent; bound the queue and apply backpressure instead of growing forever; monitor consumer lag (it is the queue's p99); give each message a key so related events stay ordered; plan for duplicates and replays, because both happen.

## Resilience

Failures are normal at scale: a machine dies, a dependency gets slow, a network drops a packet, a deploy ships a bug. Resilience is the set of choices that keep one failure from becoming an outage.

<figure class="dg">
<svg viewBox="0 0 470 320" role="img" aria-label="Circuit breaker states: closed passes calls and counts failures; open rejects calls immediately for a cooldown; half-open lets a few probes through. Success closes it, failure reopens it. Around it sit timeout, retry with jitter, bulkhead and fallback.">
<defs><marker id="t501j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t501k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="t501l" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Circuit breaker, with its neighbours</text>
<rect class="bxo" x="14" y="40" width="120" height="44" rx="6"/><text x="74" y="60" text-anchor="middle">closed</text><text class="s m" x="74" y="76" text-anchor="middle">calls pass</text>
<rect class="bxw" x="180" y="40" width="120" height="44" rx="6"/><text x="240" y="60" text-anchor="middle">open</text><text class="s m" x="240" y="76" text-anchor="middle">fail fast</text>
<rect class="bxa" x="346" y="40" width="110" height="44" rx="6"/><text x="401" y="60" text-anchor="middle">half-open</text><text class="s m" x="401" y="76" text-anchor="middle">few probes</text>
<path class="lw" d="M134,55 H178" marker-end="url(#t501l)"/>
<text class="s wa" x="156" y="48" text-anchor="middle">failures</text>
<path class="ln" d="M300,62 H344" marker-end="url(#t501j)"/>
<text class="s m" x="322" y="55" text-anchor="middle">cooldown</text>
<path class="lo" d="M346,48 H136" marker-end="url(#t501k)"/>
<text class="s ok" x="240" y="100" text-anchor="middle">probes succeed → close</text>
<path class="lw" d="M401,84 V108 H240 V86" marker-end="url(#t501l)"/>
<text class="s wa" x="330" y="122">probe fails</text>
<line class="gr" x1="14" y1="146" x2="456" y2="146"/>
<text class="h" x="14" y="170">The layer around every remote call</text>
<rect class="bx" x="14" y="184" width="212" height="34" rx="5"/><text class="s" x="120" y="206" text-anchor="middle">timeout / deadline</text>
<rect class="bx" x="238" y="184" width="212" height="34" rx="5"/><text class="s" x="344" y="206" text-anchor="middle">retry + backoff + jitter</text>
<rect class="bx" x="14" y="228" width="212" height="34" rx="5"/><text class="s" x="120" y="250" text-anchor="middle">bulkhead (own pool per dependency)</text>
<rect class="bx" x="238" y="228" width="212" height="34" rx="5"/><text class="s" x="344" y="250" text-anchor="middle">fallback / cached answer</text>
<text class="s m" x="14" y="290">Every remote call needs a deadline; only idempotent work may be retried,</text>
<text class="s m" x="14" y="306">at one layer, inside a retry budget.</text>
</svg>
<figcaption>Fail fast when a dependency is broken, probe before trusting it again, and isolate each dependency so one slow service cannot take every thread.</figcaption>
</figure>

- **Timeout / deadline**: every remote call needs one, shorter than the caller's. Without it a slow dependency holds your threads until you are out of threads. Propagate the remaining deadline downstream.
- **Retry with exponential backoff and jitter**: retries fix transient blips and amplify outages. Cap attempts (2–3), retry only idempotent operations or with idempotency keys, at one layer, and add jitter (`sleep = random(0, min(cap, base·2^n))`) so clients do not retry in lockstep.
- **Circuit breaker**: after a failure threshold, stop calling for a cooldown, then let a few probes through. Closed → open → half-open ([Fowler](https://martinfowler.com/bliki/CircuitBreaker.html), popularized by Nygard's *Release It!*).
- **Bulkhead**: separate pools (threads, connections, instances) per dependency or tenant, so one saturated dependency cannot consume all capacity.
- **Rate limiting and load shedding**: protect the system from more work than it can do. Token bucket (burst b, average r) is the default; fixed windows allow 2× bursts at boundaries; sliding logs are exact but memory-hungry. When overloaded, reject cheaply with 503 + Retry-After rather than queueing forever.
- **Graceful degradation**: serve a cached or simpler answer, drop personalization, disable an expensive feature, show a fallback. Decide it in advance; a degraded product is better than an error page.
- **Chaos engineering**: test the failure before it finds you. Define steady state, hypothesize it holds, inject a real failure (kill an instance, add latency, break a dependency) and compare. Netflix's Chaos Monkey randomly terminated production instances from 2011, and the practice has formal principles ([principlesofchaos.org](https://principlesofchaos.org/)).

A useful ordering for a review: what is the timeout? what happens on retry? what if the dependency is down for an hour? what if it is slow rather than down? what does the user see? The answer to the last one is the product decision.

## Networking and APIs

- **DNS**: name → address, with TTLs. It is the first thing clients hit, the first cache, and a common failover tool (short TTLs help, but resolvers ignore them).
- **TCP + TLS**: TCP gives ordered, reliable bytes; TLS gives encryption and identity. A fresh HTTP/1.1 over TLS connection costs 2–3 round trips before the first byte. Keep-alive and connection pools amortize it.
- **HTTP/1.1 vs 2 vs 3**: 1.1 sends one response at a time per connection and clients open several; 2 multiplexes many streams on one TCP connection but a lost packet stalls all of them (TCP head-of-line blocking); 3 runs on QUIC over UDP with per-stream loss recovery, integrates TLS 1.3, and can do 1-RTT setup (0-RTT on resumption) ([RFC 9114](https://www.ietf.org/rfc/rfc9114.html), [RFC 9000](https://www.rfc-editor.org/rfc/rfc9000.html)).
- **API styles**: REST for resources and HTTP semantics; gRPC for typed, efficient service-to-service calls (HTTP/2, protobuf); GraphQL when clients need to shape their own queries; WebSockets/SSE for server push. Pick by who the client is and what the contract needs, not fashion.
- **Load balancers**: L4 sees TCP/UDP (fast, protocol-agnostic); L7 sees HTTP (routing by path/header, TLS termination, retries, rate limits). Algorithms: round robin (equal requests), least connections/least outstanding requests (variable duration), weighted (mixed fleet), consistent hashing (cache locality), power-of-two choices (large pools). Health checks keep dead backends out; passive checks catch what active probes miss.

API design details that matter in reviews: pagination (cursor, not offset, for large changing sets), versioning, idempotency keys for POST, error codes with retry semantics (429/503 retryable, 400 not), request size limits, auth on every endpoint, and deprecation policy.

## Observability and operations

You cannot operate what you cannot see. Three signals, three uses:

- **Metrics**: cheap numeric aggregates over time (counters, gauges, histograms). Use them for dashboards, alerts and capacity. Track rate, errors, duration (RED) for services; utilization, saturation, errors (USE) for resources.
- **Logs**: detailed events for debugging. Structured (JSON), correlated with request IDs, sampled at high volume, retained with a cost-aware policy.
- **Traces**: one request's path across services, as spans with timing. The only tool that reliably answers "which of the 12 services in this request is slow".

Watch **percentiles**, not averages. A mean of 50 ms can hide 1% of requests at 10 s, and at fan-out the tail dominates: with 1% slow responses per server, a request touching 100 servers is slow 1 − 0.99^100 ≈ 63% of the time ([Dean & Barroso, *The Tail at Scale*](https://cacm.acm.org/magazines/2013/2/160173-the-tail-at-scale/fulltext)). Hedged requests (send a second copy after p95, keep the first answer) cut one BigTable benchmark's p99.9 from 1,800 ms to 74 ms for 2% more requests.

Then define **SLI** (what you measure: request success rate, latency under threshold), **SLO** (the target: 99.9% over 30 days), and **error budget** (1 − SLO). The budget turns reliability into a product decision: if the budget is left, ship features; if it is spent, freeze changes until it recovers ([Google SRE](https://sre.google/sre-book/service-level-objectives/)). Alert on **burn rate** (how fast the budget is being consumed), not on every CPU spike: a burn rate of 1 uses exactly the 30-day budget in 30 days, 36 uses 5% of it in an hour ([SRE Workbook](https://sre.google/workbook/alerting-on-slos/)).

Operational hygiene: deploys are reversible and gradual (canary → small % → all), config is versioned, dashboards are per-service, runbooks exist for every alert, and postmortems are blameless and produce a fix, not a name.

## Security and multi-tenancy

- **Authentication** (who you are) vs **authorization** (what you may do). OAuth/OIDC for identity, scopes/roles/policies for permission, short-lived tokens over long-lived secrets.
- **Secrets** in a secret manager, injected at runtime; never in code, images, logs or client-side bundles. Least privilege for every service identity.
- **Encryption** in transit (TLS everywhere, including inside the cluster) and at rest (disk/object encryption with managed keys).
- **Input validation** and output encoding at every boundary; parameterized SQL; size limits.
- **Tenant isolation**: row-level (cheap, risky), schema-level, database-level, or cell-level (separate infrastructure for each tenant group). Isolation follows the blast radius you are willing to accept and the compliance you claim.
- **Privacy**: minimize collection, set retention, support deletion, and keep PII out of logs and caches. For ML, training data is a copy of the data and inherits every obligation.

## Architecture patterns

- **Monolith → modular monolith → microservices**. Start with a monolith: one deploy, in-process calls, one database, ordinary transactions. A modular monolith enforces internal boundaries and remains the right default for most products. Microservices buy independent deploys and scaling per team, and pay with network calls, partial failure, distributed data and a platform team. The worst outcome is the **distributed monolith**: many services, still coupled, now with network failures on top.
- **Event-driven**: services publish events, others subscribe. Great decoupling and replay, harder debugging and ordering. Pair it with an outbox and idempotent consumers.
- **CQRS / event sourcing**: separate write model from read model; store events as the source of truth. Powerful audit and projections, significant complexity. Use where the audit trail or temporal queries are the product.
- **Fan-out on write vs read**: precompute each user's feed at post time (fast reads, expensive writes, bad for celebrities) or compute at read time (cheap writes, slow reads) or hybrid (write for normal users, read for celebrities).
- **Cell-based architecture**: partition customers into independent cells, each with its own full stack. A failure or bad deploy kills one cell, not everyone. Costs efficiency and duplication; buys blast-radius control.
- **Serverless**: functions and managed services, scale to zero, pay per use. Great for spiky and glue work, constrained by cold starts, timeouts and per-execution limits.

## Four whiteboard designs

The point of these is the reasoning, not the boxes. Each starts with requirements and ends with a trade-off.

### 1. URL shortener

Requirements: given a long URL, return a short one; redirect fast; links never collide; optional expiry and click counts. Scale assumption: 100M new URLs/day, 10:1 reads, 5 years.

- Writes: 100M ÷ 10^5 ≈ 1,200/s average, ~3,500/s peak. Reads ≈ 12,000/s average.
- Keys: base62 (a–z, A–Z, 0–9) of length 7 gives 62^7 ≈ 3.5 × 10^12 keys, enough for decades. Generate with a distributed counter (or a hash with collision check), encode in base62.
- Storage: ~500 B per record (short, long, owner, created) × 100M/day = 50 GB/day ≈ 18 TB/year, ~55 TB with 3 replicas. Fits a sharded KV store keyed by short code.
- Read path: cache the hot codes (a small fraction gets most traffic), then KV lookup, then HTTP 301 (permanent, browser caches it) or 302 (temporary, lets you count clicks). Choose 302 if analytics matters.
- Click counts: do not update the row synchronously; emit an event to Kafka and aggregate later.
- Trade-off: a counter is simple and collision-free but is a single point of failure unless allocated in ranges per instance; hashing is stateless but needs collision handling. Say which and why.

### 2. Rate limiter

Requirements: limit each API key to R requests/s with bursts up to B; enforce across many gateway instances; fail open or closed (decide). The token bucket is the default: tokens refill at R/s up to B, each request spends one, so over t seconds at most B + R·t pass. It allows short bursts and caps the average.

- Single instance: an in-memory bucket is enough.
- Many instances: keep the bucket in Redis, and do the read-modify-write atomically (Lua script or a Redis-native function), or each instance ends up allowing its own copy of the burst.
- Alternatives: fixed window (one `INCR` + `EXPIRE`, but 2× at boundaries), sliding window log (exact, O(limit) memory), sliding window counter (two counters, near-exact).
- Edge cases: clock skew, hot keys, Redis down (fail open = abuse possible, fail closed = outage), and returning `429` with `Retry-After`.
- Trade-off: exactness vs. per-request latency vs. memory. A gateway usually accepts approximate limits for cheap checks and enforces hard limits at a coarser granularity.

### 3. News feed

Requirements: 200M DAU, each follows ~200 accounts, posts 2/day, opens the feed 100/day. Writes ≈ 4,600/s; reads ≈ 230,000/s (peak ~600,000).

- Fan-out on read: on each open, fetch posts from 200 follows and merge. 200 × 200K = 40M post fetches/s. Too much.
- Fan-out on write: each post is pushed into 200 follower feed caches. 4,600 × 200 ≈ 920,000 writes/s. Plausible with a partitioned cache, but a celebrity with 100M followers would need 100M writes for one post.
- Hybrid: fan-out on write for normal users, fan-out on read for celebrities (merge their recent posts at read time). Precompute a bounded feed (say the last 500 ids) in Redis, hydrate the top 20 from the post store.
- Storage: feed ids 200M × 500 × 8 B ≈ 800 GB in cache; posts in a sharded store; media in object storage + CDN.
- Trade-offs: freshness vs. cost; fan-out-on-write wastes work for inactive followers; ranking needs more than chronological ids.

### 4. Payments / order pipeline

Requirements: never lose an order, never double-charge, survive a service crash mid-flow, audit everything. This is the design where correctness beats latency.

- The client sends an **idempotency key** with the create-payment request; the service stores key → response and replays it on retry.
- The order service writes `order` and an `outbox` event in one local transaction; a relay publishes the event to the payment queue. No dual write, no lost event.
- The payment worker charges the provider (itself idempotent by key), writes the result, emits `payment_succeeded` or `payment_failed`.
- Downstream steps (reserve inventory, send email, update ledger) are a **saga**: each step has a compensation (release inventory, refund, reverse ledger entry). The saga is durable and resumable; a stuck step is visible, not silently lost.
- Exactly once does not exist across the provider boundary: it is at-least-once delivery plus idempotent effects, reconciled by querying the provider for the final state.
- Trade-offs: 2PC gives atomicity but blocks; a saga gives progress but exposes intermediate states. For money, choose explicit states and reconciliation.

### 5. Chat

Requirements: 100M DAU, 40 messages/day → 4B messages/day ≈ 46,000/s writes, each message delivered to its recipients, ordered per conversation, with presence and offline push.

- Each client keeps a WebSocket to a gateway; gateways are stateless except for the connection, and a presence store maps user → gateway.
- Messages are appended to a per-conversation log with a monotonic sequence number; the conversation's shard is chosen by conversation ID, so ordering is per conversation and easy.
- Delivery is at-least-once: clients dedupe by message ID; offline recipients get a push and fetch history on reconnect.
- Media goes to object storage with signed URLs; the message carries a reference.
- Trade-offs: per-conversation ordering (easy) vs. global ordering (hard and unnecessary); storing everything vs. a hot window plus cold archive; who is online is a cache that is allowed to be wrong.

## How ML system design differs

ML system design is general system design plus four awkward things:

1. **A model is a slow, expensive, stateful-ish dependency.** Inference has a latency distribution with a heavy tail, may need a GPU, holds a KV cache or a batch, and takes minutes to load. It belongs behind a service boundary with timeouts, batching and a fallback, like any other dependency.
2. **There are two systems, not one.** The offline system (data → training → evaluation → registry) is a batch data pipeline. The online system (request → features → model → response) is a latency-sensitive service. Their meeting point is the **feature store** and the **model artifact**, and their failure mode is **training-serving skew**: the same feature computed two ways. The long read [ML System Design](../../book/ch15/01-ml-system-design.md) walks this.
3. **The data is the product and the risk.** Labels are expensive and sometimes wrong; the schema changes underneath you; the feedback loop trains on its own output (popular items get shown, clicked and become more popular); and a data change can silently move the model without any code change. Data validation, point-in-time correctness and versioning are not optional.
4. **Evaluation is multi-layered.** Offline metrics (NDCG, AUC) are proxies for online metrics (CTR, latency) which are proxies for business metrics (retention, revenue). Each link needs an A/B test, and the model needs shadow mode, canaries and drift monitoring before it is trusted.

The architecture that results is still the reference picture: edge, stateless service, cache, store, queue, workers, observability. You have added a model service, a feature store, a training pipeline and a feedback loop, and every general rule still applies to each of them. A recommendation system at 200M users is a caching-and-sharding problem with a ranker in it; the ranker is not what pages you at 3 a.m.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Left: a general web system with edge, service, cache, database and queue. Right: the same skeleton with ML additions: training pipeline, feature store with offline and online stores, model registry, inference service and feedback loop.">
<defs><marker id="t501m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t501n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">General system</text>
<text class="h" x="262" y="20">+ ML layer</text>
<rect class="bx" x="14" y="32" width="100" height="30" rx="5"/><text class="s" x="64" y="52" text-anchor="middle">client</text>
<rect class="bx" x="14" y="76" width="100" height="30" rx="5"/><text class="s" x="64" y="96" text-anchor="middle">edge / gateway</text>
<rect class="bxa" x="14" y="120" width="100" height="30" rx="5"/><text class="s" x="64" y="140" text-anchor="middle">service</text>
<rect class="bxa" x="14" y="164" width="100" height="30" rx="5"/><text class="s" x="64" y="184" text-anchor="middle">cache</text>
<rect class="bx" x="14" y="208" width="100" height="30" rx="5"/><text class="s" x="64" y="228" text-anchor="middle">database</text>
<rect class="bx" x="14" y="252" width="100" height="30" rx="5"/><text class="s" x="64" y="272" text-anchor="middle">queue / workers</text>
<path class="la" d="M64,62 V74" marker-end="url(#t501m)"/><path class="la" d="M64,106 V118" marker-end="url(#t501m)"/><path class="la" d="M64,150 V162" marker-end="url(#t501m)"/><path class="la" d="M64,194 V206" marker-end="url(#t501m)"/><path class="la" d="M64,238 V250" marker-end="url(#t501m)"/>
<line class="gr dash" x1="236" y1="10" x2="236" y2="370"/>
<rect class="bxo" x="258" y="32" width="190" height="30" rx="5"/><text class="s" x="353" y="52" text-anchor="middle">same edge + service</text>
<rect class="bxo" x="258" y="76" width="190" height="30" rx="5"/><text class="s" x="353" y="96" text-anchor="middle">inference service (GPU)</text>
<rect class="bxa" x="258" y="120" width="190" height="30" rx="5"/><text class="s" x="353" y="140" text-anchor="middle">feature store</text>
<rect class="bx" x="258" y="164" width="90" height="30" rx="5"/><text class="s" x="303" y="184" text-anchor="middle">offline</text>
<rect class="bx" x="358" y="164" width="90" height="30" rx="5"/><text class="s" x="403" y="184" text-anchor="middle">online</text>
<rect class="bxa" x="258" y="208" width="190" height="30" rx="5"/><text class="s" x="353" y="228" text-anchor="middle">training pipeline → registry</text>
<rect class="bxa" x="258" y="252" width="190" height="30" rx="5"/><text class="s" x="353" y="272" text-anchor="middle">monitoring + evaluation</text>
<path class="lw" d="M353,282 V304 H220 V47 H256" marker-end="url(#t501n)"/>
<text class="s wa" x="290" y="322">feedback loop: logs become labels</text>
<text class="s m" x="14" y="304">Every ML box still needs timeouts,</text>
<text class="s m" x="14" y="320">replicas, queues and dashboards.</text>
<text class="s m" x="14" y="350">The skeleton does not change;</text>
<text class="s m" x="14" y="366">the model is one more dependency.</text>
</svg>
<figcaption>ML adds a model service, a feature store, a training pipeline and a feedback loop; the general-system skeleton around them stays.</figcaption>
</figure>

## The checklist

Before you call a design done:

- [ ] Requirements written: scale, latency, availability, consistency, cost, what happens when wrong.
- [ ] Estimates done: QPS (peak), storage (with replicas), bandwidth, in-flight, servers/shard count.
- [ ] One diagram: client → edge → service → data, plus async and cross-cutting.
- [ ] Data model: the key, one row/document, the indexes, the access patterns it serves.
- [ ] Hot path: cache strategy, timeout, retry, fallback, what happens at 10×.
- [ ] Failure story: a node dies, a dependency is slow, a region is lost, a deploy is bad, a queue backs up.
- [ ] Consistency: which parts are strong, which eventual, and what the user sees when they diverge.
- [ ] Idempotency: every mutating API and every consumer.
- [ ] Observability: the metrics that would tell you it is broken, and the SLO.
- [ ] Security: authn, authz, secrets, encryption, tenant isolation, PII.
- [ ] Trade-offs stated out loud, with the alternative you rejected and why.

## Sources

Primary and near-primary sources used above:

- Amazon Dynamo, DeCandia et al., SOSP 2007: https://cdn.amazon.science/ac/1d/eb50c4064c538c8ac440ce6a1d91/dynamo-amazons-highly-available-key-value-store.pdf
- Spanner, Corbett et al., OSDI 2012: https://www.usenix.org/system/files/conference/osdi12/osdi12-final-16.pdf
- CAP proof, Gilbert & Lynch, 2002: https://www.cs.princeton.edu/courses/archive/spr22/cos418/papers/cap.pdf
- PACELC, Abadi, 2012: https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf
- Consistent hashing, Karger et al., STOC 1997: https://dl.acm.org/doi/10.1145/258533.258660
- The Tail at Scale, Dean & Barroso, CACM 2013: https://cacm.acm.org/magazines/2013/2/160173-the-tail-at-scale/fulltext
- Raft, Ongaro & Ousterhout, USENIX ATC 2014: https://raft.github.io/raft.pdf
- Kafka design: https://kafka.apache.org/44/design/design/
- Google SRE, SLOs: https://sre.google/sre-book/service-level-objectives/ ; burn-rate alerting: https://sre.google/workbook/alerting-on-slos/
- PostgreSQL transactions and isolation: https://www.postgresql.org/docs/current/transaction-iso.html
- Stripe idempotent requests: https://docs.stripe.com/api/idempotent_requests
- AWS SQS visibility timeout: https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html
- AWS Well-Architected availability: https://docs.aws.amazon.com/wellarchitected/latest/framework/rel-availability-and-recovery-objectives.html
- The Twelve-Factor App: https://12factor.net/
- Principles of Chaos Engineering: https://principlesofchaos.org/
- HTTP/3 RFC 9114: https://www.ietf.org/rfc/rfc9114.html ; QUIC RFC 9000: https://www.rfc-editor.org/rfc/rfc9000.html
- Universal Scalability Law, Gunther: https://arxiv.org/html/0808.1431
- Latency numbers, Bonér's classic compilation: https://gist.github.com/jboner/2841832 ; Google SRE rule of thumb: https://sre.google/static/pdf/rule-of-thumb-latency-numbers-letter.pdf
- B-tree vs LSM, CACM "Algorithms Behind Modern Storage Systems": https://cacm.acm.org/practice/algorithms-behind-modern-storage-systems
- Circuit breaker, Fowler: https://martinfowler.com/bliki/CircuitBreaker.html
- Saga and outbox patterns: https://microservices.io/patterns/data/saga.html , https://microservices.io/patterns/data/transactional-outbox.html
- Back-of-the-envelope estimation, bytebytego: https://bytebytego.com/courses/system-design-interview/back-of-the-envelope-estimation
- Repo long read: [ML System Design](../../book/ch15/01-ml-system-design.md)
