# 451 Feature stores and training-serving skew

**Part:** 12 MLOps
**Section:** Data Foundations
**Status:** done
**Method:** primary sources (Google, Uber, Feast, Tecton/Databricks, Hopsworks) plus a local Feast lab run

## Idea

A model is trained on one table of numbers and asked to predict from another. When those two tables disagree, offline scores stay high while production quietly gets worse. That gap is **training-serving skew**. A **feature store** attacks it by making one feature definition feed both the historical store used for training and the low-latency store used for serving, with **point-in-time correctness** so a training row never sees the future. This note covers the skew itself, the two stores, the time semantics, freshness, and how Feast implements the idea.

---

## 1. The training-serving skew trap

### The definition

Google's Rules of Machine Learning define it broadly:

> "Training-serving skew is a difference between performance during training and performance during serving. This skew can be caused by:
> - A discrepancy between how you handle data in the training and serving pipelines.
> - A change in the data between when you train and when you serve.
> - A feedback loop between your model and your algorithm."
>
> — [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

The first bullet is the one engineers can fix directly. The second is often drift, not a bug. The third is a system-design problem: the model's own decisions change the data it will later learn from.

Google's production-ML course splits the input problem into **schema skew** (training and serving data do not share a schema) and **feature skew** (the engineered values differ), and gives the golden rule: make training and production mimic each other as closely as possible ([Google ML crash course: monitoring](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring)).

### A concrete divergence

The BiteBridge recommendation model uses `avg_order_value_30d`.

- The **training** pipeline computes it in Spark over the lakehouse: the last 30 **calendar days**, excluding cancelled orders.
- The **serving** microservice computes it in Python from Redis: the last **720 rolling hours**, including cancelled orders.

Both are "30 days". For a normal user the numbers are close. For a weekend-heavy user they are not. The model learned a decision boundary on the first number and is now handed the second. Nothing crashes. No alert fires. Offline AUC still looks fine because offline evaluation uses the training definition. The damage shows up as a slow slide in business metrics over months.

This is the pattern that makes skew expensive: **it is silent, systematic, and invisible from inside the notebook**.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One order event feeds two implementations of the same feature: the training path computes 30 calendar days and gets 34.2, the serving path computes 720 rolling hours and gets 41.7. The model was trained on the first number and receives the second, with no error or alert.">
<defs><marker id="p451a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One feature name, two implementations</text>
<rect class="bxa" x="170" y="40" width="140" height="32" rx="5"/>
<text x="240" y="61" text-anchor="middle">order events</text>
<path class="ln" d="M220,72 V96 H105 V118" marker-end="url(#p451a)"/>
<path class="lw" d="M260,72 V96 H375 V118" marker-end="url(#p451a)"/>
<rect class="bx" x="30" y="120" width="150" height="42" rx="5"/>
<text x="105" y="138" text-anchor="middle">training (Spark)</text>
<text class="s m" x="105" y="155" text-anchor="middle">30 calendar days</text>
<rect class="bxw" x="300" y="120" width="150" height="42" rx="5"/>
<text x="375" y="138" text-anchor="middle">serving (Python)</text>
<text class="s m" x="375" y="155" text-anchor="middle">720 rolling hours</text>
<path class="ln" d="M105,162 V188" marker-end="url(#p451a)"/>
<path class="ln" d="M375,162 V188" marker-end="url(#p451a)"/>
<rect class="bxo" x="45" y="190" width="120" height="36" rx="5"/>
<text class="l" x="105" y="214" text-anchor="middle">34.2</text>
<rect class="bxw" x="315" y="190" width="120" height="36" rx="5"/>
<text class="l" x="375" y="214" text-anchor="middle">41.7</text>
<line class="gr" x1="20" y1="250" x2="460" y2="250"/>
<text class="wa" x="240" y="274" text-anchor="middle">the model learned on 34.2 and now receives 41.7</text>
<text class="s m" x="240" y="292" text-anchor="middle">no error, no alert: just a quiet drop in production</text>
</svg>
<figcaption>The same feature computed by two code paths drifts to two values; the model never sees the change.</figcaption>
</figure>

### Why offline metrics lie

Offline evaluation joins features and labels from the same historical table. That table was usually produced by the same pipeline that trained the model, so the evaluation inherits the training-time definition. Serving is the only place where the other definition exists. You cannot find the bug by re-reading the training code; you find it by comparing what training computed with what serving actually sent.

### Four common causes

| Cause | What it looks like | Fix |
|---|---|---|
| Two implementations of one feature | Python/SQL in training, Java/Go/another SQL in serving; nulls, time zones, refund rules differ | Define once, generate both paths from that definition |
| Different time semantics | Training uses complete history with hindsight; serving uses data that has arrived so far | Same event-time windows, same lateness rules on both paths |
| Different preprocessing | Scaler mean fitted in training and hardcoded; serving recomputes on the request batch; category order differs | Serialize the fitted transform with the model, or move it into the feature definition |
| Different data sources | Training joins a clean warehouse table; serving reads a live operational DB with nulls, different casing or units | Read the same source, or reconcile explicitly |

Sources: [Snowplow Signals: what is training-serving skew](https://signals.snowplow.io/learning/feature-stores/what-is-training-serving-skew), [Ploomber: training-serving skew](https://ploomber.io/blog/train-serve-skew/).

A fifth cause is subtler: **point-in-time leakage**. The training row contains a feature computed after the outcome. The model looks brilliant offline and cannot reproduce it live, because at prediction time that information does not exist yet. That is covered in section 4.

### Detection

The Rules of ML say the best solution is to monitor skew explicitly. Their strongest recommendation is Rule #29: save the features actually used at serving time, log them, and train or verify from that log. Rule #32 adds: reuse code between training and serving whenever possible, and avoid two languages for the two paths.

Google's Data Validation system (TFDV) operationalizes this ([TFDV guide](https://www.tensorflow.org/tfx/data_validation/get_started)):

- **Schema skew** — training and serving data do not conform to the same schema.
- **Feature skew** — the same example has different feature values in training and serving.
- **Distribution skew** — the distributions differ, for example because of biased sampling.

TFDV key-joins corresponding training and serving examples, compares feature values, and computes L-infinity or Jensen-Shannon distance for distributions. The Data Validation paper reports the payoff: in the Google Play recommender, a few features were always missing from serving logs but present in training; removing that skew improved app install rate by **2%** in an online A/B experiment ([Data Validation for Machine Learning, MLSys 2019](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf)).

### Defences, in order of value

1. **One implementation.** Serialize the whole fitted pipeline (every transform plus the model) and call the same artifact in both places.
2. **Shared feature library.** If features are computed before the model, import the same module from the training job and the serving path. Not copied — imported.
3. **Log and compare.** Sample serving requests with their entity keys and feature values, recompute the training definition for the same keys, compare distributions feature by feature.
4. **Monitor with a schema.** Encode expected types, domains and skew thresholds so a pipeline change is caught before a model change.
5. **Prefer the narrow definition.** Distinguish skew (two paths disagree at the same moment) from drift (both paths agree, the world moved). They have different fixes: repair versus retrain.

---

## 2. Feature stores

### What a feature store is

A feature store is an ML-specific data system that ([Databricks/Tecton: what is a feature store](https://www.databricks.com/blog/what-is-a-feature-store)):

- runs pipelines that transform raw data into feature values,
- stores and manages the feature data and metadata, and
- serves feature data consistently for training and inference.

It is "the interface between models and data". The defining promise is not storage; it is **one definition, two access modes**: a historical, point-in-time-correct read for training and a low-latency latest-value read for inference.

### A short history

| Year | Event |
|---|---|
| 2017 | Uber publishes Michelangelo, including a centralized Feature Store with about **10,000 features**, Hive for offline and Cassandra for online ([Uber blog](https://www.uber.com/blog/michelangelo-machine-learning-platform/)) |
| 2018 | Hopsworks ships an open-source feature store ([Hopsworks](https://www.hopsworks.ai/post/feature-store-the-missing-data-layer-in-ml-pipelines)) |
| 2018–19 | Gojek and Google Cloud develop Feast; open sourced early 2019 ([Google Cloud blog](https://cloud.google.com/blog/products/ai-machine-learning/introducing-feast-an-open-source-feature-store-for-machine-learning)) |
| 2020 | Feast joins LF AI & Data as an incubation project ([LF AI & Data](https://lfaidata.foundation/blog/2020/11/10/feast-joins-lf-ai-data-as-new-incubation-project/)); Tecton is founded by Michelangelo alumni; AWS announces SageMaker Feature Store |
| 2024 | Uber's Palette feature store hosts **20,000+ features** ([Uber](https://www.uber.com/us/en/blog/from-predictive-to-generative-ai/)) |
| 2025 | Databricks acquires Tecton ([Databricks](https://www.databricks.com/blog/tecton-joining-databricks-power-real-time-data-personalized-ai-agents)) |

One correction to a common telling: Tecton was founded by engineers from Uber's Michelangelo team, not by Feast's creator. Feast's creator, Willem Pienaar, joined Tecton in November 2020 while remaining a Feast maintainer ([Tecton announcement](https://www.globenewswire.com/news-release/2020/11/16/2127715/0/en/tecton-becomes-feast-core-contributor-to-build-the-most-advanced-open-source-feature-store-for-machine-learning.html)).

### The five components

The modern reference architecture ([Databricks/Tecton](https://www.databricks.com/blog/what-is-a-feature-store)):

1. **Transformation** — batch, streaming or on-demand code that turns raw data into features.
2. **Storage** — an offline layer (warehouse/lakehouse) and an online layer (key-value store).
3. **Serving** — point-in-time retrieval for training and low-latency retrieval for inference.
4. **Monitoring** — freshness, null rate, drift, and online/offline consistency.
5. **Feature registry** — definitions, owners, schemas, versions, lineage, and who consumes what.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Feature store architecture. Sources feed feature pipelines. Pipelines write to an offline store with full history and to an online store with the latest value per entity; materialization copies history to latest. A registry holds definitions used by both stores. Training reads the offline store with a point-in-time join; serving reads the online store in milliseconds.">
<defs><marker id="p451b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One definition, two stores</text>
<rect class="bx" x="16" y="40" width="132" height="60" rx="5"/>
<text class="h" x="82" y="60" text-anchor="middle">sources</text>
<text class="s m" x="82" y="80" text-anchor="middle">events · tables</text>
<rect class="bxa" x="332" y="40" width="132" height="60" rx="5"/>
<text class="h" x="398" y="60" text-anchor="middle">registry</text>
<text class="s m" x="398" y="80" text-anchor="middle">definitions</text>
<text class="s m" x="398" y="94" text-anchor="middle">schema · owners</text>
<path class="ln" d="M82,100 V138" marker-end="url(#p451b)"/>
<rect class="bx" x="16" y="140" width="132" height="48" rx="5"/>
<text x="82" y="160" text-anchor="middle">pipelines</text>
<text class="s m" x="82" y="178" text-anchor="middle">batch or stream</text>
<path class="ln" d="M148,164 H178" marker-end="url(#p451b)"/>
<rect class="bxa" x="180" y="140" width="120" height="48" rx="5"/>
<text x="240" y="160" text-anchor="middle">offline store</text>
<text class="s m" x="240" y="178" text-anchor="middle">full history</text>
<rect class="bxa" x="344" y="140" width="120" height="48" rx="5"/>
<text x="404" y="160" text-anchor="middle">online store</text>
<text class="s m" x="404" y="178" text-anchor="middle">latest value</text>
<path class="la" d="M240,188 V212 H404 V190" marker-end="url(#p451b)"/>
<text class="s ac" x="322" y="206" text-anchor="middle">materialize</text>
<path class="ln dash" d="M380,100 V120 H240 V138" marker-end="url(#p451b)"/>
<path class="ln dash" d="M416,100 V138" marker-end="url(#p451b)"/>
<rect class="bxo" x="40" y="260" width="160" height="44" rx="5"/>
<text x="120" y="279" text-anchor="middle">training</text>
<text class="s m" x="120" y="296" text-anchor="middle">point-in-time join</text>
<rect class="bxo" x="280" y="260" width="160" height="44" rx="5"/>
<text x="360" y="279" text-anchor="middle">serving</text>
<text class="s m" x="360" y="296" text-anchor="middle">in milliseconds</text>
<path class="ln" d="M200,188 V236 H120 V258" marker-end="url(#p451b)"/>
<path class="ln" d="M444,188 V236 H360 V258" marker-end="url(#p451b)"/>
</svg>
<figcaption>Pipelines fill both stores from one definition; training joins history and serving reads the latest value.</figcaption>
</figure>

### What it buys, and what it does not

It buys: reuse across models, one definition of a feature, point-in-time joins, online freshness, discovery, and an audit trail.

It does not buy: correct source data, good feature ideas, or free latency. A feature store is a consistency and management layer. If the upstream table is wrong, the store serves wrong values consistently. If nobody owns the feature definitions, it becomes a well-organized catalog of duplicates.

### When you do not need one

Several practitioners argue for restraint ([Snowplow: do you need a feature store](https://signals.snowplow.io/learning/feature-stores/do-you-need-a-feature-store), [Tacnode](https://tacnode.io/post/do-you-need-a-feature-store), [Xebia](https://xebia.com/blog/you-still-don-t-need-a-feature-store/)):

- one model, one team, no feature reuse;
- all scoring is nightly batch in the warehouse, so training and scoring run the same query;
- features come from one table and a materialized view plus a cache is enough;
- the real problem is data quality, not feature management.

The usual trigger is the second or third model that reads the same features, or a move from nightly batch to live requests. Then the online store and the dual-path consistency become worth their operational cost.

---

## 3. Offline and online stores

A feature store is usually **two databases behind one definition**.

| | Offline store | Online store |
|---|---|---|
| Purpose | Build training sets, batch scoring, backfills | Serve one feature vector per request |
| Data | Full history, every entity and timestamp | Latest value per entity key |
| Storage | Warehouse or lakehouse: BigQuery, Snowflake, Redshift, S3/Parquet, Spark, Postgres | Key-value or narrow-row DB: Redis, DynamoDB, Cassandra, Bigtable, Postgres, SQLite |
| Access pattern | Large scans and joins over millions of rows | Point lookup by key, single-digit milliseconds |
| Consistency | Strong, batch | Often eventually consistent |
| Cost driver | Storage and compute per query | Memory/IOPS and request volume |
| Failure mode | Wrong join, leakage, stale partition | Stale value, missing key, materialization lag |

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Offline store: a wide table scanned for many label rows, seconds to minutes, terabytes. Online store: one key looked up in a hash table, one row returned in milliseconds, gigabytes.">
<defs><marker id="p451c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Different access patterns, different stores</text>
<rect class="bx" x="14" y="36" width="220" height="200" rx="6"/>
<text class="h" x="124" y="58" text-anchor="middle">offline store</text>
<text class="s m" x="124" y="76" text-anchor="middle">training and batch scoring</text>
<rect class="bxa" x="30" y="90" width="188" height="72"/>
<path class="ln" d="M30,108 H218 M30,126 H218 M30,144 H218 M67,90 V162 M104,90 V162 M141,90 V162 M178,90 V162"/>
<path class="la" d="M30,178 H218" marker-end="url(#p451c)"/>
<text class="s ac" x="124" y="194" text-anchor="middle">scan rows for 50k labels</text>
<text class="s m" x="124" y="216" text-anchor="middle">minutes · terabytes</text>
<rect class="bx" x="246" y="36" width="220" height="200" rx="6"/>
<text class="h" x="356" y="58" text-anchor="middle">online store</text>
<text class="s m" x="356" y="76" text-anchor="middle">one request, one entity</text>
<rect class="bxa" x="262" y="94" width="92" height="30" rx="4"/>
<text class="s mono" x="308" y="113" text-anchor="middle">user:u001</text>
<path class="la" d="M354,109 H384" marker-end="url(#p451c)"/>
<rect class="bx" x="386" y="94" width="64" height="30" rx="4"/>
<text class="s" x="418" y="113" text-anchor="middle">hash</text>
<rect class="bxo" x="300" y="146" width="112" height="26" rx="4"/>
<text class="s mono" x="356" y="163" text-anchor="middle">7, 30.0</text>
<path class="la" d="M418,124 V136 H356 V144" marker-end="url(#p451c)"/>
<text class="s m" x="356" y="192" text-anchor="middle">one row · milliseconds</text>
<text class="s m" x="356" y="214" text-anchor="middle">gigabytes · in memory</text>
<text class="s m" x="240" y="256" text-anchor="middle">same feature definition, two very different read shapes</text>
</svg>
<figcaption>The offline store is scanned in bulk; the online store is a single key lookup. That is why one feature needs two stores.</figcaption>
</figure>

Feast's own documentation states the split plainly: an **offline store** is an interface for historical time-series feature values stored in data sources; it is used to build training datasets and to materialize features into the online store ([Feast: offline store](https://docs.feast.dev/getting-started/components/offline-store)). The **online store** holds, for each entity key, only the latest feature values, and is filled by **materialization** ([Feast: online store](https://docs.feast.dev/getting-started/components/online-store)).

### Why they are separate

The access patterns are fundamentally different. A Delta Lake or BigQuery table can answer "give me all features for these 50,000 label rows" in seconds, but a single-key lookup may take hundreds of milliseconds. A Redis hash answers a single key in under a millisecond, but is a terrible place to scan history. The book's one-liner is right: the lakehouse is built for analytical queries, the online store for point lookups.

The online store is not a cache of the offline store in the "throw it away and recompute" sense. It is the authoritative record of what the model would have seen at a given moment, which is exactly what training rows must reproduce.

### Materialization

Materialization reads the offline history, computes the latest value per entity, and writes it to the online store. It is the bridge and the most common source of freshness bugs. In Feast:

```bash
# bring the online store up to a timestamp
feast materialize-incremental 2026-12-22T00:00:00
# or materialize an explicit window
feast materialize 2024-01-01T00:00:00 2024-02-01T00:00:00
```

`materialize-incremental` starts from each feature view's last materialization end, or on the first run from `now - ttl`. That default is a trap for old data: if the TTL is one day and the data is two years old, the first incremental run materializes nothing. I reproduced exactly that in the lab (section 7).

### Registry

The registry is the metadata catalog: applied entities, feature views, feature services, sources, schemas. Feast stores it as a protobuf file or in SQL, and the serving pods cache it. Registry refresh is itself a freshness/performance trade-off: a long cache TTL is faster but delays a new feature definition reaching serving ([Feast: registry](https://docs.feast.dev/getting-started/components/registry), [Feast: online server performance tuning](https://docs.feast.dev/how-to-guides/online-server-performance-tuning)).

### Keeping the two consistent

The store must keep offline and online values reconciled:

- **Batch materialization** copies the latest offline values on a schedule.
- **Streaming or push writes** update the online store as events arrive, and should also land in the offline store for later training.
- **Monitoring** compares a sample of online keys against the offline latest value to catch skipped windows or a stream writer that only wrote one side.

The literature calls this the online/offline skew problem, and it is distinct from training/serving skew: here both paths are supposed to represent the same feature, but the plumbing between the two stores dropped something ([Managed Geo-Distributed Feature Store](https://arxiv.org/abs/2305.20077)).

---

## 4. Point-in-time correctness

### The as-of join

For each training example you have an entity key and a **label timestamp**: the moment the outcome was decided or the prediction would have been made. Point-in-time (PIT) correctness means the feature values joined to that row are exactly the values that were available at that timestamp, no later.

The operation is an **AS OF join**: for each label row, take the feature row with the greatest timestamp `<=` the label timestamp. Tecton describes it this way and adds a crucial refinement: it joins on `_effective_timestamp`, the earliest time the value was actually available in the online store, which is always `>=` the feature's event timestamp ([Tecton: constructing training data](https://docs.tecton.ai/docs/reading-feature-data/reading-feature-data-for-training/constructing-training-data)).

Feast implements the same idea and calls it a "last known good value" temporal join ([Feast: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)):

- The entity dataframe must have `event_timestamp`.
- It is an **upper bound, inclusive**.
- Feast scans backward from it, at most `ttl` into the past.
- The TTL is relative to **each entity row's timestamp**, not to the wall clock when the query runs.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Timeline for user u001. Feature rows exist at January 10, January 13 and January 15. The label row is January 14. The point-in-time join picks January 13, the latest row at or before the label, and never January 15. A four-day TTL bracket shows the search window measured back from the label timestamp.">
<defs><marker id="p451d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Point-in-time join for u001</text>
<text class="s ac" x="200" y="52" text-anchor="middle">label: Jan 14</text>
<path class="la" d="M200,60 V104"/>
<path class="ln" d="M30,120 H450"/>
<rect class="bxa" x="84" y="112" width="12" height="12"/>
<rect class="bxa" x="164" y="112" width="12" height="12"/>
<rect class="bxw" x="224" y="112" width="12" height="12"/>
<path class="lo" d="M176,110 V82 H196" marker-end="url(#p451d)"/>
<text class="s ok" x="188" y="76" text-anchor="end">joined</text>
<text class="s wa" x="290" y="76" text-anchor="middle">future row</text>
<path class="lw dash" d="M230,88 V110"/>
<text class="s m" x="90" y="140" text-anchor="middle">Jan 10</text>
<text class="s m" x="170" y="140" text-anchor="middle">Jan 13</text>
<text class="s m" x="230" y="140" text-anchor="middle">Jan 15</text>
<text class="s m" x="450" y="140" text-anchor="end">time</text>
<path class="ln dash" d="M90,150 V170 H200 V150"/>
<text class="s m" x="180" y="188" text-anchor="middle">TTL = 4 days: search back from each label</text>
<rect class="bxo" x="30" y="216" width="12" height="12"/>
<text class="s" x="50" y="227">used: latest row at or before the label time</text>
<rect class="bxw" x="30" y="240" width="12" height="12"/>
<text class="s" x="50" y="251">future row: must never be used</text>
<rect class="bx" x="30" y="264" width="12" height="12"/>
<text class="s" x="50" y="275">older than TTL: treated as missing</text>
</svg>
<figcaption>For each label row the store returns the latest feature row at or before its timestamp, bounded by the TTL.</figcaption>
</figure>

### Why it matters

If a user churned on January 15 and you train with features from January 20, the model learns from the churn itself (for example "days since last order" collapsed to zero because the account is closed). Offline AUC jumps; live performance does not. This is leakage, not skew in the narrow sense, but it produces the same symptom: offline metrics that cannot be reproduced in production.

Other leakage shapes:

- **Target leakage** — a feature computed from the label, like `refund_amount` when the label is "was refunded".
- **Time travel through dimension tables** — joining today's `customer_segment` table onto last year's events.
- **Wrong timestamp** — using the row's ingestion time instead of the event time, or the label time instead of the prediction time.
- **Window boundary mismatch** — training windows close on calendar days, serving windows on rolling hours.
- **Backfilled rows** — a value corrected or backfilled after the label time, but with an event timestamp before it.

That last one is the subtle case. Feast's default PIT join constrains only the feature's **event timestamp**. If a data source also has a `created_timestamp`, Feast uses it to deduplicate rows with the same event timestamp, but does not filter on it. A value created after the label row can still be returned. `filter_by_created_timestamp=True` adds `created_timestamp <= entity_timestamp` and excludes those rows ([Feast: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="One feature row has event time January 10 and created time February 1. A label row at January 13 sees it as valid by event time, but the row did not exist on January 13. The default point-in-time join returns it, a leak; filter_by_created_timestamp=True rejects it.">
<defs><marker id="p451e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Event time vs created time</text>
<text class="s m" x="20" y="66">event time</text>
<path class="ln" d="M30,86 H450"/>
<rect class="bx" x="134" y="78" width="12" height="12"/>
<text class="s m" x="140" y="108" text-anchor="middle">Jan 10</text>
<text class="s ac" x="240" y="56" text-anchor="middle">label: Jan 13</text>
<path class="la" d="M240,62 V104"/>
<text class="s m" x="20" y="152">created time</text>
<path class="ln" d="M30,172 H450"/>
<rect class="bxw" x="374" y="164" width="12" height="12"/>
<text class="s m" x="380" y="194" text-anchor="middle">Feb 1</text>
<path class="lw dash" d="M146,92 C220,110 300,150 374,162"/>
<text class="s m" x="210" y="160" text-anchor="middle">same row, two clocks</text>
<text class="s wa" x="240" y="226" text-anchor="middle">default join: uses it, because Jan 10 &lt;= Jan 13</text>
<text class="s ok" x="240" y="248" text-anchor="middle">filter_by_created_timestamp: rejects it, created after Jan 13</text>
</svg>
<figcaption>A backfilled row can pass the event-time check while not having existed at label time; the created timestamp closes that hole.</figcaption>
</figure>

### Verified in the lab

I ran Feast 0.69.0 locally with a Parquet offline store and SQLite online store. One feature view, `user_stats` (`orders_30d`, `avg_order_value_30d`), TTL 4 days, rows for `u001` at Jan 10 (3 orders), Jan 13 (5), Jan 15 (7).

Historical retrieval for `u001` gave:

| entity timestamp | joined value | why |
|---|---|---|
| Jan 12 | 3 | latest row at or before Jan 12 is Jan 10 |
| Jan 14 | 5 | latest row at or before Jan 14 is Jan 13 |
| Jan 20 | null | Jan 15 is 5 days back, outside the 4-day TTL |

That is the whole contract in three rows: never a future row, always the latest past row, and null when the past is too old.

Then I added a row for `u003` with event time Jan 10 but `created` Feb 1, and queried as of Jan 13:

```text
filter_by_created_timestamp=False -> [99]
filter_by_created_timestamp=True  -> [nan]
```

The default join happily used a value that did not exist on Jan 13. This is exactly the backfill leak the flag exists for.

### The training/serving contract

PIT correctness is only half of the promise. The other half: the value a PIT join returns for a historical row should equal the value the online store **would have served** at that moment. That requires:

- the same feature definition for both stores,
- the online store's value to carry the same event-time and created-time semantics,
- TTL and expiry rules applied consistently on both sides,
- materialization to cover the same window the training data uses.

Tecton expresses this by computing an `_effective_timestamp` for each value; Feast exposes the created-timestamp filter; both are attempts to make "available at time T" a real, queryable property rather than an assumption.

---

## 5. Feature freshness

### Definitions

- **Freshness** = `now − timestamp of the newest value available` for a feature and entity.
- **Source lag** = event time to arrival in the source table/topic.
- **Materialization lag** = source arrival to the online store write.
- **End-to-end freshness** = event time to servable value; the sum of the lags plus compute.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A timeline from event to request. The event occurs, arrives in the source, is materialized into the online store, and is read by a request. Source lag, materialization lag and end-to-end freshness are shown as bars. If materialization stops, reads still succeed with an old value.">
<defs><marker id="p451f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Freshness is a chain of delays</text>
<path class="ln" d="M30,70 H450" marker-end="url(#p451f)"/>
<circle class="fa" cx="60" cy="70" r="5"/>
<circle class="fa" cx="180" cy="70" r="5"/>
<circle class="fa" cx="320" cy="70" r="5"/>
<circle class="fa" cx="430" cy="70" r="5"/>
<text class="s m" x="60" y="52" text-anchor="middle">event</text>
<text class="s m" x="180" y="52" text-anchor="middle">in source</text>
<text class="s m" x="320" y="52" text-anchor="middle">online</text>
<text class="s m" x="430" y="52" text-anchor="middle">read</text>
<rect class="bxa" x="60" y="100" width="120" height="20" rx="3"/>
<text class="s m" x="60" y="94">source lag</text>
<rect class="bxa" x="180" y="140" width="140" height="20" rx="3"/>
<text class="s m" x="180" y="134">materialization lag</text>
<rect class="bxo" x="60" y="180" width="370" height="20" rx="3"/>
<text class="s m" x="60" y="174">end-to-end freshness</text>
<text class="s m" x="240" y="226" text-anchor="middle">freshness = now − newest value available online</text>
<text class="s wa" x="240" y="252" text-anchor="middle">if materialization stops, reads still succeed with an old value</text>
<text class="s m" x="240" y="274" text-anchor="middle">so freshness needs an SLO per feature view</text>
</svg>
<figcaption>The three delays compose into end-to-end freshness; a successful read says nothing about how old the value is.</figcaption>
</figure>

Freshness is a property of the **online** path. The offline store is allowed to be hours or days behind; training reads history, not now.

### TTL is not freshness

TTL says how far back a lookup may go. Freshness says how old the newest value actually is. They interact but are not the same:

- A value older than TTL may still be returned online in Feast, marked `OUTSIDE_MAX_AGE` rather than `PRESENT` ([Feast: feature view](https://docs.feast.dev/getting-started/concepts/feature-view)).
- An entity that stopped generating events keeps its last value until it expires. That may be correct (a dormant user) or a silent failure (a dead pipeline). Per-entity freshness separates the two.

Tecton's TTL documentation makes the cost trade-off explicit: TTL limits how much data is written to and kept in the online store, and a shorter TTL lowers Redis/DynamoDB storage cost but means values expire sooner ([Tecton: feature view ttl](https://docs.tecton.ai/docs/defining-features/feature-views/the-ttl-parameter-in-feature-views)).

### Batch, streaming, or both

| Need | Cadence | Example |
|---|---|---|
| Value changes slowly | Daily or weekly batch | Country of residence, tenure |
| Value changes hourly, decisions tolerate an hour | Hourly batch | 30-day order count |
| Value must reflect the last seconds | Stream | Fraud count in the last 10 minutes, session features |

Streaming is not automatically better. If the model is retrained nightly, a feature that is seconds fresh meets a model that is a day old. If the source feed itself is 10 minutes late, a streaming aggregator on top is still 10 minutes late, at ten times the cost. Batch cadence should be chosen from the decision loop, not from fashion.

### Freshness as an SLO

Mature teams treat freshness like latency: an SLI, an SLO, an error budget, and alerts ([Feast: feature server monitoring](https://feast.dev/blog/feast-feature-server-monitoring/), [System Overflow: monitoring freshness](https://www.systemoverflow.com/learn/ml-feature-stores/feature-freshness/monitoring-freshness-and-handling-staleness-in-production)):

- per-feature-view staleness (`feast_feature_freshness_seconds` in Feast's Prometheus metrics),
- per-entity freshness, to catch a dropped partition that an average hides,
- materialization success/failure and duration,
- online/offline consistency on a sample of keys.

Then decide what happens when the budget is blown: serve a declared default, fall back to a simpler model, fail closed, or refuse to score. That policy belongs in the feature contract, not in an implicit `None` returned by the store.

---

## 6. Feast

### What it is

Feast is an open-source feature store with a Python SDK and CLI. It was developed by Gojek and Google Cloud in 2018, open sourced in early 2019, and has been an LF AI & Data project since November 2020 ([Feast docs](https://docs.feast.dev/)).

Its architecture is deliberately thin ([Feast: architecture overview](https://docs.feast.dev/getting-started/architecture/overview)):

- **Registry** — metadata catalog (file protobuf or SQL).
- **Offline store** — an interface over your existing warehouse/lakehouse (BigQuery, Snowflake, Redshift, file/Dask, Spark, Trino, Postgres…), used for historical retrieval and materialization.
- **Online store** — an interface over a low-latency KV store (SQLite, Redis, DynamoDB, Cassandra, Bigtable, Postgres, and many more).
- **Feature server** — optional REST service exposing `/get-online-features` for non-Python clients.
- **Provider** — the bundle that picks default stores for an environment (`local`, `gcp`, `aws`).

Feast does not own your data. A data source points at a table, file or topic you already have; Feast reads it, joins it, and materializes selected values.

### Object model

| Object | Meaning |
|---|---|
| `Project` | Top-level namespace |
| `Entity` | The thing features describe; its `join_keys` are the lookup keys (`user_id`, `driver_id`) |
| `DataSource` | Where the data lives (`FileSource`, `BigQuerySource`, `KafkaSource`, `PushSource`) |
| `FeatureView` | A named, versioned group of features from one source, with entities and TTL |
| `OnDemandFeatureView` | Request-time transformation over existing features and request data |
| `StreamFeatureView` | Feature view with stream and batch sources |
| `FeatureService` | A named group of features for one model version; the recommended retrieval unit |
| `SavedDataset` | A persisted historical retrieval |

The entity is the join key. A feature view with zero entities is possible (global aggregates), one entity is the common case, and several entities form a composite key ([Feast: entity](https://docs.feast.dev/getting-started/concepts/entity), [Feast: feature view](https://docs.feast.dev/getting-started/concepts/feature-view)).

### What Feast is not

- It is not a compute engine. Batch transformations happen in your warehouse/Spark; Feast orchestrates the read, not the feature SQL.
- It is not an orchestrator. You schedule `materialize` with Airflow or cron.
- It is not a streaming engine. Push sources accept events from your streaming job; Feast does not run Flink for you.
- It is not a model registry, though feature services help pin what a model version uses.

That thinness is the point: it plugs into the infrastructure you already run. It is also why the operational burden is real: you own the online store, the materialization jobs, and the uptime of the serving path.

---

## 7. Feast implementation

### Configuration

```yaml
# feature_repo/feature_store.yaml
project: bitebridge
provider: local
registry: data/registry.db          # file registry; SQL is also supported
online_store:
  type: sqlite                     # local dev; Redis/DynamoDB/... in production
  path: data/online_store.db
entity_key_serialization_version: 3
```

### Definitions

```python
# feature_repo/feature_definitions.py
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

user = Entity(name="user", join_keys=["user_id"])

source = FileSource(
    name="user_stats_source",
    path="data/user_stats.parquet",
    timestamp_field="event_timestamp",       # when the value was true
    created_timestamp_column="created",      # when it became available
)

user_stats = FeatureView(
    name="user_stats",
    entities=[user],
    ttl=timedelta(days=4),                   # max lookback for PIT joins
    schema=[
        Field(name="orders_30d", dtype=Int64),
        Field(name="avg_order_value_30d", dtype=Float32),
    ],
    source=source,
)
```

### Lifecycle

```bash
feast apply                 # register definitions, create online tables
feast materialize ...       # offline history -> online store
```

```python
from feast import FeatureStore
store = FeatureStore(repo_path=".")

# historical, point-in-time correct: one row per label event
train = store.get_historical_features(
    entity_df=labels,       # columns: entity keys + event_timestamp
    features=["user_stats:orders_30d", "user_stats:avg_order_value_30d"],
).to_df()

# online, latest value: one row per entity key, no timestamp
served = store.get_online_features(
    features=["user_stats:orders_30d", "user_stats:avg_order_value_30d"],
    entity_rows=[{"user_id": "u001"}],
).to_dict()
```

### The local lab, with real output

I installed Feast 0.69.0 in a Python 3.11 venv, created a repo with the config above, and materialized a tiny Parquet dataset.

```text
$ feast materialize-incremental 2026-12-22T00:39:34
Materializing 1 feature views to 2026-12-22 ... into the sqlite online store.
user_stats from 2026-12-18 ... to 2026-12-22 ...:

$ get_online_features(...)
{'user_id': ['u001','u002','u999'], 'orders_30d': [None, None, None], ...}
```

Nothing was materialized: the first incremental run looks back only one TTL (4 days) from now, and the data is from 2024. After an explicit window:

```text
$ feast materialize 2024-01-01T00:00:00 2024-02-01T00:00:00
$ get_online_features(...)
{'user_id': ['u001','u002','u999'], 'orders_30d': [7, 7, None], 'avg_order_value_30d': [30.0, 30.0, None]}
```

Two lessons: the online store only contains what was materialized in the chosen window, and unknown entity keys return null rather than an error. A serving path must treat null as a first-class case.

### Gotchas

- **TTL from the first materialization.** `materialize-incremental` on a fresh store starts at `now - ttl`, not at the beginning of history.
- **Registry cache.** Serving pods may not see a new feature view for `registryTTLSeconds`; use background refresh in production.
- **Feature views are not free.** Each distinct feature view in an online request is a separate store read; consolidate features that share an entity and a schedule.
- **Schema inference is a convenience, not a contract.** Declare fields explicitly so a source column rename fails loudly.
- **Push sources.** For streaming values, write to a `PushSource`; Feast writes both online and offline so training can still reproduce the stream.

---

## 8. Historical and online retrieval

### Historical retrieval

Input: an **entity dataframe** with entity keys, `event_timestamp`, and optionally labels and request-time values. Output: a `RetrievalJob` that becomes a DataFrame, Arrow table, Ray dataset, or persisted dataset ([Feast: feature retrieval](https://docs.feast.dev/getting-started/concepts/feature-retrieval)).

Key properties:

- One output row per input row, with features joined as of each row's timestamp.
- The input may be a Pandas frame or a SQL query (useful for large label sets).
- Multiple feature views can be joined in one call, as long as the entity frame contains all their entity keys.
- Feast also supports entity-less historical retrieval by `start_date`/`end_date` for some offline stores (Postgres, Dask, Spark, Ray, Trino); this is for time-series or population-level training where you do not have a pre-built entity list.
- It is also the right call for batch scoring: set every `event_timestamp` to now and you get the latest values in bulk.

### Online retrieval

Input: `entity_rows` (a list of dicts of join keys) and feature references or a feature service. Output: a dict of lists, one value per entity.

Key properties:

- No timestamps: the online store holds only the latest value per key.
- Missing keys return null; the caller decides the fallback.
- It can be called in-process through the SDK or over HTTP through the feature server:

```python
requests.post("http://localhost:6566/get-online-features", json={
    "features": ["user_stats:orders_30d"],
    "entities": {"user_id": [1001, 1002]},
})
```

Feast reports typical p50 online store latency of under 1 ms for Redis, 2–5 ms for DynamoDB, 3–10 ms for PostgreSQL, and sub-2 ms p99 with pre-computed feature vectors in its own benchmark ([Feast: online server performance tuning](https://docs.feast.dev/how-to-guides/online-server-performance-tuning)). Treat these as vendor benchmarks on their hardware, not guarantees.

### Matching the two shapes

The training request and the serving request must describe the same feature set:

- use a **FeatureService** per model version in both paths, not ad-hoc string lists;
- keep the entity keys and their types identical (`int64` user id in training, string in serving is a classic silent mismatch);
- apply the same defaults for missing entities;
- log the serving vector so the training set can be rebuilt from it (Rules of ML #29).

### Latency budget

At serving time, the feature lookup usually sits inside a request with a hard deadline. The online store read dominates; registry lookups are cached, on-demand transforms add CPU, and serialization adds a little. Practical rules:

- co-locate the feature server and the online store in the same region/zone;
- batch multiple feature views into as few round trips as possible;
- pre-compute whole feature vectors when a service spans many views;
- measure p50/p95/p99, not the mean.

---

## 9. The working checklist

Before calling a feature platform "done":

1. One definition per feature; training and serving import the same code or read the same store.
2. Every training row has the label timestamp, and the join is an AS OF join bounded by TTL.
3. Entity timestamps are event times, not ingestion times; time zones are explicit.
4. Created/available timestamps are tracked and filtered when backfills can leak.
5. The online store is materialized over the same window the training data covers.
6. Freshness has an SLO per feature view, and a stale-value policy exists.
7. Serving features are logged with request ids and entity keys; a skew job compares them with training.
8. Schema validation runs on both paths (types, domains, missing columns).
9. Missing entity keys have a declared default and a metric.
10. The registry, feature services and consumers are versioned; you can answer "which model uses this feature?".

The one-sentence summary: **a feature store is a contract that the same feature means the same thing at training time and at serving time, and point-in-time correctness is how that contract is enforced.**

---

## Sources

Primary:

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (Rules 5, 29, 31, 32, 33, 37; training-serving skew definition)
- Google, [Production ML systems: monitoring](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring) (schema vs feature skew)
- Breck et al., [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf), MLSys 2019 (skew categories, Google Play 2% result)
- Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf), NeurIPS 2015 (data dependencies, CACE, configuration debt)
- Uber, [Meet Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/) and [Palette Meta Store Journey](https://www.uber.com/us/en/blog/palette-meta-store-journey/)
- Feast, [documentation](https://docs.feast.dev/): [point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins), [feature retrieval](https://docs.feast.dev/getting-started/concepts/feature-retrieval), [offline store](https://docs.feast.dev/getting-started/components/offline-store), [online store](https://docs.feast.dev/getting-started/components/online-store), [registry](https://docs.feast.dev/getting-started/components/registry), [quickstart](https://docs.feast.dev/getting-started/quickstart)
- Tecton/Databricks, [What is a Feature Store?](https://www.databricks.com/blog/what-is-a-feature-store) and [Constructing Training Data](https://docs.tecton.ai/docs/reading-feature-data/reading-feature-data-for-training/constructing-training-data)
- Hopsworks, [Feature Store: the missing data layer](https://www.hopsworks.ai/post/feature-store-the-missing-data-layer-in-ml-pipelines)
- LF AI & Data, [Feast joins as incubation project](https://lfaidata.foundation/blog/2020/11/10/feast-joins-lf-ai-data-as-new-incubation-project/) and Google Cloud, [Introducing Feast](https://cloud.google.com/blog/products/ai-machine-learning/introducing-feast-an-open-source-feature-store-for-machine-learning)

Secondary:

- [Snowplow Signals: what is training-serving skew](https://signals.snowplow.io/learning/feature-stores/what-is-training-serving-skew)
- [Ploomber: training-serving skew](https://ploomber.io/blog/train-serve-skew/)
- [TFDV guide](https://www.tensorflow.org/tfx/data_validation/get_started)
- [Orr et al., Managing ML Pipelines: Feature Stores and the Coming Wave of Embedding Ecosystems](https://arxiv.org/abs/2108.05053)
- [Schlegel & Sattler, MLOps: Overview, Definition, and Architecture](https://arxiv.org/abs/2205.02302)
- [Managed Geo-Distributed Feature Store: Architecture and System Design](https://arxiv.org/abs/2305.20077)
- [Redis feature store docs](https://redis.io/docs/latest/develop/use-cases/feature-store/)
- [Feast: online server performance tuning](https://docs.feast.dev/how-to-guides/online-server-performance-tuning)
