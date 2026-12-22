# 446 — The Running Example: BiteBridge

**Part:** MLOps
**Status:** done
**Method:** read the in-repo long read first, then check every mechanism it touches against the project's own documentation.

## Why a running example at all

Data Foundations is a list of systems: storage, pipelines, orchestration, versioning, feature stores, labels, validation, catalogs, privacy. Read as a list, each one is an answer to a question nobody asked yet. Read against one company, each one is an answer to "where does this hurt BiteBridge?"

That is the job of a running example in a curriculum: it gives every later abstraction a referent. When a section says "point-in-time join", you can ask which BiteBridge row it builds. When it says "orchestrator", you can ask who restarts the 2 AM job. The company stays small on purpose so the answer is traceable by hand.

## The example exactly as the long read gives it

The source is the long read [Data Infrastructure](../../book/ch15/02-data-infrastructure.md), which sits in this same section.

| Fact | Value |
| --- | --- |
| Company | BiteBridge, a tiny food-delivery startup |
| Restaurants | 3 |
| Regular customers | 5 |
| Engineer | 1 (you) |
| Events the app tracks | `order_placed`, `delivery_completed`, `rating_submitted` |
| Model to build | a recommender: which restaurant will this user order from next? |
| What the data work must provide | somewhere to store events, compute features, keep label history, validate everything, and serve features at prediction time |
| Scale claim | start with 3 restaurants so you can trace every byte; the architecture scales to 3000, and 5 customers become 5 million |

The long read is explicit that the small numbers are a teaching device, not a limit: "If you can trace every byte through every system with three restaurants, architecture scales to three thousand. Problems stay same. Scale makes them louder."

## The three events

The long read names the three events and nothing more. The field lists below are the minimum shape a real app would emit for each; they are illustrative, not quoted from the book.

| Event | Emitted when | Minimum fields | Why BiteBridge keeps it |
| --- | --- | --- | --- |
| `order_placed` | checkout | `order_id`, `user_id`, `restaurant_id`, `order_total`, `event_time` | builds the features and supplies the label |
| `delivery_completed` | driver drops the food | `order_id`, `delivered_at`, `driver_id` | delivery time, SLA and ops questions |
| `rating_submitted` | after delivery | `order_id`, `rating` (1–5), `event_time` | feedback, and a target for a quality model |

One table with one `event` column is enough at this size. The type of the row tells you which fields to expect; a wide table with nullable columns is the usual first design and the reason validation comes later.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A sample BiteBridge event table with five rows: an order placed at Jan 5 for 18 dollars at r1, a delivery completed, a rating of 5, an order at Jan 12 for 14 dollars at r3, and an order at Jan 20 for 22 dollars at r2. Order rows are highlighted.">
<text class="h" x="16" y="22">The event table after a few days</text>
<rect class="bxa" x="16" y="34" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="52">ts</text><text class="s mono" x="146" y="52">user</text><text class="s mono" x="206" y="52">event</text><text class="s mono" x="346" y="52">rest.</text><text class="s mono" x="416" y="52">total</text>
<rect class="bxo" x="16" y="62" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="80">01-05 10:02</text><text class="s mono" x="146" y="80">u001</text><text class="s mono" x="206" y="80">order_placed</text><text class="s mono" x="346" y="80">r1</text><text class="s mono" x="416" y="80">18.00</text>
<rect class="bx" x="16" y="90" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="108">01-05 10:31</text><text class="s mono" x="146" y="108">u001</text><text class="s mono" x="206" y="108">delivery_completed</text><text class="s mono" x="346" y="108">r1</text><text class="s mono" x="416" y="108">–</text>
<rect class="bx" x="16" y="118" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="136">01-05 18:20</text><text class="s mono" x="146" y="136">u001</text><text class="s mono" x="206" y="136">rating_submitted</text><text class="s mono" x="346" y="136">r1</text><text class="s mono" x="416" y="136">5</text>
<rect class="bxo" x="16" y="146" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="164">01-12 19:45</text><text class="s mono" x="146" y="164">u001</text><text class="s mono" x="206" y="164">order_placed</text><text class="s mono" x="346" y="164">r3</text><text class="s mono" x="416" y="164">14.00</text>
<rect class="bxo" x="16" y="174" width="448" height="28" rx="3"/>
<text class="s mono" x="26" y="192">01-20 20:05</text><text class="s mono" x="146" y="192">u001</text><text class="s mono" x="206" y="192">order_placed</text><text class="s mono" x="346" y="192">r2</text><text class="s mono" x="416" y="192">22.00</text>
<text class="s m" x="16" y="222">Highlighted rows are orders; the same table holds deliveries and ratings.</text>
</svg>
<figcaption>One append-only table holds every event; the <code>event</code> column says which kind each row is.</figcaption>
</figure>

## What the model predicts

The long read's goal sentence is "recommendation model that predicts which restaurant user orders from next". That is a ranking problem, not a yes/no classification: for one user you order the three restaurants by likelihood, and the label is the one they actually chose.

Feature names that appear across the long read's examples: `orders_30d`, `avg_order_value`, `last_order_date`, `avg_order_value_30d`, `unique_restaurants_30d`. The label is the restaurant of the next order, which the app already records, so the recommender gets its labels for free.

The long read's Prefect snippet raises when `metrics["ndcg"] < 0.65`. NDCG (normalized discounted cumulative gain) is the standard graded ranking metric: gain per result discounted by position, divided by the best possible ordering. The 0.65 is an illustrative gate in example code, not a benchmark and not a claim about BiteBridge's quality.

With five customers the model is mostly cold start: a handful of orders per user, three items to rank. That is fine, because the example is about plumbing, not accuracy. A recommender that is right by luck still exercises every pipe.

## The war story: one feature, two definitions

The long read's central failure is worth pinning down. `avg_order_value_30d` is computed twice:

- offline, in Spark over the lakehouse, as 30 calendar days;
- online, in a Python microservice over Redis, as a rolling 720 hours.

Two codebases, two definitions of "30 days". For most users the difference is small. For weekend-heavy users it is not, and predictions skew. Production is worse than offline, but not enough to trip an alert, so nobody notices for three months.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One feature name splits into two implementations: training computes 30 calendar days with Spark over the lakehouse, serving computes a rolling 720 hours with Python and Redis. The two numbers differ, the model gets different inputs, and offline metrics stay fine while production degrades without an alert.">
<defs><marker id="d446a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d446b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Same name, two numbers</text>
<rect class="bxa" x="140" y="34" width="200" height="30" rx="5"/><text class="s mono" x="240" y="53" text-anchor="middle">avg_order_value_30d</text>
<path class="ln" d="M210,64 L120,96" marker-end="url(#d446a)"/>
<path class="ln" d="M270,64 L360,96" marker-end="url(#d446a)"/>
<rect class="bx" x="16" y="100" width="210" height="70" rx="5"/>
<text class="s" x="121" y="120" text-anchor="middle">training</text>
<text class="s m" x="121" y="138" text-anchor="middle">Spark over the lakehouse</text>
<text class="s m" x="121" y="156" text-anchor="middle">30 calendar days</text>
<rect class="bx" x="254" y="100" width="210" height="70" rx="5"/>
<text class="s" x="359" y="120" text-anchor="middle">serving</text>
<text class="s m" x="359" y="138" text-anchor="middle">Python + Redis cache</text>
<text class="s m" x="359" y="156" text-anchor="middle">rolling 720 hours</text>
<text class="s mono ac" x="121" y="192" text-anchor="middle">Jan 1 .. Jan 30</text>
<text class="s mono wa" x="359" y="192" text-anchor="middle">last 720 h</text>
<path class="ln" d="M121,202 V218" marker-end="url(#d446a)"/>
<path class="ln" d="M359,202 V218" marker-end="url(#d446a)"/>
<rect class="bxw" x="86" y="220" width="308" height="42" rx="5"/>
<text class="s wa" x="240" y="238" text-anchor="middle">two feature values for one name</text>
<text class="s m" x="240" y="254" text-anchor="middle">offline looks fine; online degrades; no alert</text>
</svg>
<figcaption>The same feature name is computed by two code paths with two definitions, so training and serving disagree.</figcaption>
</figure>

The fix in the long read is a feature store: one definition, two storage layers. The offline store keeps history for training; the online store keeps the latest values for low-latency serving. Feast documents exactly that split, with `get_historical_features` for training and `get_online_features` for serving.

Point-in-time correctness is the hard part. A training row for an event on Jan 20 must see features as they were on Jan 20, not as they are today. Feast's docs describe the same rule: it scans backward from each entity row's timestamp up to the feature view's TTL, and the TTL is relative to each row, not to "now". They also document the backfill trap: by default a corrected value created after the row's timestamp can still be returned, unless you ask for `filter_by_created_timestamp=True`.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Point-in-time join for u001 at Jan 14 with a one-day TTL. Feature rows exist on Jan 10, Jan 13, Jan 15 and Jan 16. The join takes Jan 13, the latest row at or before Jan 14 within the TTL. Jan 10 is stale, Jan 15 and Jan 16 are future data and would leak. A backfilled row with event time Jan 13 but created Jan 28 needs a created-timestamp filter.">
<defs><marker id="d446c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d446d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Point-in-time join for u001 at Jan 14</text>
<text class="s ac" x="240" y="46" text-anchor="middle">row time</text>
<path class="la" d="M240,52 V112"/>
<path class="ln" d="M20,120 H460"/>
<rect class="bx" x="66" y="106" width="12" height="12"/><rect class="bxo" x="156" y="106" width="12" height="12"/><rect class="bxw" x="266" y="106" width="12" height="12"/><rect class="bxw" x="326" y="106" width="12" height="12"/>
<text class="s m" x="72" y="140" text-anchor="middle">Jan 10</text>
<text class="s ok" x="162" y="140" text-anchor="middle">Jan 13</text>
<text class="s wa" x="272" y="140" text-anchor="middle">Jan 15</text>
<text class="s wa" x="332" y="140" text-anchor="middle">Jan 16</text>
<text class="s ac" x="240" y="140" text-anchor="middle">Jan 14</text>
<path class="lo" d="M164,104 V84" marker-end="url(#d446c)"/>
<text class="s ok" x="164" y="78" text-anchor="middle">joined</text>
<path class="ln dash" d="M162,150 V158 H240 V150"/>
<text class="s m" x="201" y="174" text-anchor="middle">TTL = 1 day</text>
<rect class="bx" x="20" y="196" width="12" height="12"/><text class="s" x="40" y="207">stale: older than the TTL, not used</text>
<rect class="bxo" x="20" y="216" width="12" height="12"/><text class="s" x="40" y="227">used: latest row at or before the row time</text>
<rect class="bxw" x="20" y="236" width="12" height="12"/><text class="s" x="40" y="247">future: after the row time, a leak</text>
<text class="s m" x="20" y="270">A backfilled Jan 13 row created on Jan 28 also needs a created-time filter.</text>
</svg>
<figcaption>The store picks the latest feature row at or before each training row's timestamp, inside the TTL, and never a later one.</figcaption>
</figure>

## Batch or stream? The decision BiteBridge actually faces

The long read gives two BiteBridge workloads with opposite answers:

- the recommender: yesterday's orders are fresh enough, so a nightly batch job is enough;
- fraud detection: you must score before the driver leaves the restaurant, so seconds matter and you need a streaming path.

Its rule: stream when stale data can cause a costly wrong decision and that cost exceeds the price of always-on streaming. Otherwise batch. It also warns that most teams overestimate how many features need real time.

The mechanics behind each side are documented: Kafka keeps events durably in topics, decoupled from consumers, and retains them by configuration rather than deleting on read; Flink assigns one event to several overlapping windows when the slide is smaller than the window size.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two BiteBridge workloads. The recommender runs as a nightly batch in Spark because one-day-old data is fine. Fraud detection runs as a continuous stream over Kafka and Flink because it must score before the driver leaves. The rule at the bottom: stream only when the cost of stale data is greater than the cost of always-on streaming.">
<defs><marker id="d446e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="16" y="34" width="210" height="150" rx="6"/>
<text class="h" x="121" y="58" text-anchor="middle">recommendation</text>
<text class="s" x="32" y="86">nightly batch</text>
<text class="s m" x="32" y="108">Spark over the lakehouse</text>
<text class="s m" x="32" y="130">staleness: one day</text>
<text class="s m" x="32" y="152">cost of stale: small</text>
<text class="s ok" x="32" y="174">yesterday is fresh enough</text>
<rect class="bxw" x="254" y="34" width="210" height="150" rx="6"/>
<text class="h" x="359" y="58" text-anchor="middle">fraud</text>
<text class="s" x="270" y="86">continuous stream</text>
<text class="s m" x="270" y="108">Kafka → Flink</text>
<text class="s m" x="270" y="130">staleness: seconds</text>
<text class="s m" x="270" y="152">cost of stale: a stolen order</text>
<text class="s wa" x="270" y="174">score before the driver leaves</text>
<path class="la" d="M226,109 H250" marker-end="url(#d446e)"/>
<rect class="bxa" x="16" y="206" width="448" height="40" rx="5"/>
<text class="s" x="240" y="222" text-anchor="middle">Rule: stream only when the cost of stale data</text>
<text class="s" x="240" y="238" text-anchor="middle">is greater than the cost of always-on streaming.</text>
</svg>
<figcaption>Two BiteBridge models, two answers: batch for the recommender, a stream for fraud.</figcaption>
</figure>

## The pieces, in the order the section adds them

| Topic | BiteBridge question it answers | Failure it prevents |
| --- | --- | --- |
| 447 Where data lives | where do the three event streams land? | a swamp with no schema, or a rigid warehouse that cannot hold raw events |
| 448 How data moves | nightly features or live scoring? | stale features, or streaming built where batch was enough |
| 449 Orchestration | who runs the 2 AM job, retries it, backfills it? | silent cron: a broken job and a week of stale data |
| 450 Versioning data like code | which exact dataset trained this model? | an unreproducible run, and no answer to "did the data change?" |
| 451 Feature stores and training-serving skew | what is `avg_order_value_30d`, once? | two definitions, three months of silent degradation |
| 452 Labels, quality, discovery, privacy | where do labels come from, what is correct, who owns it, what may leave? | expensive labels, silent corruption, duplicated pipelines, leaked personal data |
| 453 Data-centric AI | where do you improve the dataset instead of the model? | chasing model tweaks when the data is the problem |

The long read in the same section covers all of them at book depth; these notes only pin down the example they share.

## Scaling from 3 to 3000

What stays: the three event types, the feature definitions, the offline/online split, point-in-time joins and the quality gates. That is the long read's claim, and it is the reason to start small.

What gets louder:

- **Cardinality.** Three restaurants become three thousand; the label space, the embedding tables and the skew all grow with it.
- **Volume.** Simple arithmetic, not a measurement: if each customer orders once a day, five customers give five orders a day and five million give five million. The pipeline does not care about the names, only the rate.
- **Skew.** A few restaurants take most orders, so per-item averages are noisy for the tail and stable for the head. `avg_order_value_30d` per user is not the same distribution at 5 customers and 5M.
- **Label cost.** The long read's photo-quality example: 10 photos × 5 restaurants = 50 labels, done in an afternoon; 20 × 5000 = 100,000 labels, which needs a labeling system, agreement checks and active learning.
- **Lookup latency.** A lakehouse is built for analytical scans, not single-entity lookups; serving needs an online store in the single-digit-millisecond range.
- **People.** One engineer can hold the whole system in their head. At a few dozen practitioners nobody can, and a catalog stops being optional.

## What is invented and what is real

BiteBridge is fictional. The company, its three restaurants and five customers are teaching devices from the long read; the numbers are not measurements and should not be quoted as benchmarks. The tools named around it are real projects with public documentation, and the failure modes (skew, leakage, silent schema changes, stale cron jobs) are ordinary production failures, not BiteBridge-specific ones.

## Sources

- **Data Infrastructure long read** (in repo): `content/book/ch15/02-data-infrastructure.md` — BiteBridge's company facts, events, model goal, war story, and the scaling claim.
- **Delta Lake docs**, *Table batch reads and writes*: https://docs.delta.io/delta-batch/ — `timestampAsOf` / `versionAsOf`, 30-day default log retention, `VACUUM` and time travel.
- **Apache Iceberg spec**: https://iceberg.apache.org/spec/ — snapshots, metadata files, point-in-time reads via `snapshot-log`.
- **Apache Iceberg docs**, *Branching and Tagging*: https://iceberg.apache.org/docs/latest/branching/ — named snapshots and their lifecycle.
- **Apache Kafka**, *Introduction*: https://kafka.apache.org/intro — durable topics, retention, decoupled producers and consumers, partitioning.
- **Apache Flink docs**, *Windowing TVF*: https://nightlies.apache.org/flink/flink-docs-stable/docs/sql/reference/queries/window-tvf/ — `HOP` windows overlap when the slide is smaller than the size.
- **Apache Airflow docs**, *Dags*: https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html — DAG = tasks, dependencies, schedule, retries.
- **Dagster docs**, *Defining assets*: https://docs.dagster.io/guides/build/assets/defining-assets — assets as the unit of the pipeline.
- **Prefect docs**, *Quickstart*: https://docs.prefect.io/v3/get-started/quickstart — `@flow` and `@task`.
- **DVC docs**, *Get started*: https://dvc.org/doc/start/data-management/data-versioning (site: https://dvc.org/doc) — `.dvc` pointer files in Git, data in a remote.
- **lakeFS docs**: https://docs.lakefs.io/ — branch, commit, merge, revert and tags over object storage.
- **Feast docs**, *Overview*: https://docs.feast.dev/getting-started/concepts/overview — offline vs online retrieval, `get_historical_features`, `get_online_features`.
- **Feast docs**, *Point-in-time joins*: https://docs.feast.dev/getting-started/concepts/point-in-time-joins — TTL relative to each row, and the created-timestamp filter for backfills.
- **Great Expectations docs**, *Try GX Core*: https://docs.greatexpectations.io/docs/core/introduction/try_gx — expectations, suites, checkpoints.
- **TensorFlow Data Validation docs**: https://www.tensorflow.org/tfx/data_validation/get_started — schema inference, anomalies, skew and drift comparators.
- **DataHub docs**, *What is DataHub?*: https://docs.datahub.com/docs/features — catalog, discovery, lineage, governance.
- **McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*** (2016): https://arxiv.org/abs/1602.05629 — federated learning: data stays on devices, only updates are aggregated.

## Recall

1. What are the three BiteBridge events, and which one gives the recommender its label?
2. Why does the long read start with three restaurants and five customers?
3. What exactly went wrong with `avg_order_value_30d`, and what does a feature store change?
4. Why is a point-in-time join not enough if a feature row was backfilled later?
5. Which BiteBridge workload needs streaming, and which is fine on batch?

<details><summary>Answers</summary>

1. `order_placed`, `delivery_completed`, `rating_submitted`. `order_placed` records the restaurant the user chose, which is the label.
2. So every byte can be traced through every system by hand. The architecture is the same at 3000 restaurants and 5 million customers; the problems just get louder.
3. It was computed as 30 calendar days in training (Spark) and as rolling 720 hours in serving (Redis), in two codebases. A feature store gives one definition and populates both the offline and the online store from it.
4. A point-in-time join by event time can still return a value that was computed or corrected after the training row existed. Filtering by the created timestamp keeps that information out.
5. Fraud detection needs streaming, because the score must exist before the driver leaves. The recommender is fine on a nightly batch.

</details>
