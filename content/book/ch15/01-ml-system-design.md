# ML System Design

## Idea
A model is only the chef. The full system around it (data, features, serving, feedback) decides if users get good predictions. This section walks from a business problem to a full ML system design.

## Picture
```mermaid
flowchart LR
    accTitle: ML System Design
    accDescr: Flowchart: Business problem; ML formulation input, output, consumer, speed; Metrics offline, online, business; Data strategy; Features feature store; Model baseline first; ...
  A["Business problem"] --> B["ML formulation<br/>input, output, consumer, speed"]
  B --> C["Metrics<br/>offline, online, business"]
  C --> D["Data strategy"]
  D --> E["Features<br/>feature store"]
  E --> F["Model<br/>baseline first"]
  F --> G["Training pipeline<br/>model registry"]
  G --> H["Serving<br/>batch, real-time, hybrid"]
  H --> I["Users act"]
  I -->|"feedback loop"| D
```

Third beautifully trained model died when production traffic hit. I stopped ignoring everything around model. Could discuss attention mechanisms for hours, could not explain how prediction reaches user at two in morning. Here dive.

ML system design = discipline of architecting full lifecycle of machine learning product — from moment business person says "we want to predict X" to moment prediction reaches real user, and moment *after* that, when you learn whether prediction was any good. Term took formal shape after Google published landmark 2015 paper on technical debt in ML systems. Since then, core interview topic at major tech companies.

## The Restaurant That Only Hired a Chef

Open restaurant. Pour every dollar into hiring world's greatest chef. Michelin stars. Flawless technique. Food coming out of kitchen: extraordinary.

But no host to seat guests. No waiter to take orders. No refrigerator — ingredients sit on counter. No dishwasher — plates pile up. No menu, so customers do not know what is available. Nobody checks whether customers liked food.

Chef brilliant. Restaurant fails in week.

Same in most ML projects. Model — chef — gets 95% of attention. Everything around it — data collection, feature engineering, serving infrastructure, monitoring, feedback — becomes afterthought. Google published diagram in 2015 paper every ML engineer should know. ML model code? Tiny rectangle in center. Everything around it — data verification, feature extraction, configuration, serving, monitoring — dwarfs it.

Took me two failed production deployments to learn this. I kept thinking "if model good enough, rest sorts itself out." Wrong. Mediocre model inside well-designed system beats brilliant model inside broken one. Every time. Brilliant model that cannot retrain when data shifts, cannot serve within latency budget, and cannot tell you when wrong — liability, not asset.

We keep coming back to restaurant. Chef matters. Restaurant around chef decides whether anyone eats.

## From Business Problem to ML Problem

First step in ML system design — part most people rush — is to *not* talk about models. Talk about business.

Make it concrete. We work at small streaming service called StreamFlix. Product manager says: "People aren't finding movies they like. Can ML help?" Business problem. Job: translate it into ML problem.

Start tiny. StreamFlix has three users — Alice, Bob, Carol — and five movies. Alice watched and liked "The Matrix" and "Inception." Bob watched "The Matrix" and "Toy Story." Carol watched "Inception" and "Frozen." Full picture:

```text
              Matrix  Inception  Toy Story  Frozen  Interstellar
Alice           ✓        ✓
Bob             ✓                    ✓
Carol                    ✓                     ✓
```

Business question: what should StreamFlix show each user next? Translation step. Turn "people aren't finding movies" into **ranking problem** — for each user, score every unseen movie and show highest-scoring ones first.

Single sentence — "score every unseen movie for each user and rank by score" — is ML problem formulation. It defines input (user-movie pair), output (relevance score), consumer (homepage), and task type (ranking). Without this clarity, teams wander for months. I once watched team spend six months building binary classifier — "will this user like this movie, yes or no?" — when product needed ranker. Different problems. Different loss functions, evaluation, and serving patterns.

<figure class="dg">
<svg viewBox="0 0 490 278" role="img" aria-label="The StreamFlix user by movie grid. Watched cells have a tick. Every unseen cell gets a model score, and the scores are sorted for the homepage."><title>The StreamFlix user by movie grid. Watched cells have a tick. Every unseen cell gets a model score, and the scores are sorted for the homepage.</title><desc>The ML problem: score each unseen user-movie cell, sort the scores, and show the top ones on the homepage.</desc>
<defs><marker id="b1501a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Score every unseen cell, then rank</text>
<text class="s" x="125" y="58" text-anchor="middle">Matrix</text>
<text class="s" x="203" y="58" text-anchor="middle">Inception</text>
<text class="s" x="281" y="58" text-anchor="middle">Toy Story</text>
<text class="s" x="359" y="58" text-anchor="middle">Frozen</text>
<text class="s" x="437" y="46" text-anchor="middle">Inter-</text>
<text class="s" x="437" y="60" text-anchor="middle">stellar</text>
<text x="14" y="90">Alice</text>
<text x="14" y="124">Bob</text>
<text x="14" y="158">Carol</text>
<rect class="bxo" x="86" y="68" width="78" height="34"/><text x="125" y="90" text-anchor="middle">✓</text>
<rect class="bxo" x="164" y="68" width="78" height="34"/><text x="203" y="90" text-anchor="middle">✓</text>
<rect class="bxa" x="242" y="68" width="78" height="34"/><text class="ac" x="281" y="90" text-anchor="middle">?</text>
<rect class="bxa" x="320" y="68" width="78" height="34"/><text class="ac" x="359" y="90" text-anchor="middle">?</text>
<rect class="bxa" x="398" y="68" width="78" height="34"/><text class="ac" x="437" y="90" text-anchor="middle">?</text>
<rect class="bxo" x="86" y="102" width="78" height="34"/><text x="125" y="124" text-anchor="middle">✓</text>
<rect class="bxa" x="164" y="102" width="78" height="34"/><text class="ac" x="203" y="124" text-anchor="middle">?</text>
<rect class="bxo" x="242" y="102" width="78" height="34"/><text x="281" y="124" text-anchor="middle">✓</text>
<rect class="bxa" x="320" y="102" width="78" height="34"/><text class="ac" x="359" y="124" text-anchor="middle">?</text>
<rect class="bxa" x="398" y="102" width="78" height="34"/><text class="ac" x="437" y="124" text-anchor="middle">?</text>
<rect class="bxa" x="86" y="136" width="78" height="34"/><text class="ac" x="125" y="158" text-anchor="middle">?</text>
<rect class="bxo" x="164" y="136" width="78" height="34"/><text x="203" y="158" text-anchor="middle">✓</text>
<rect class="bxa" x="242" y="136" width="78" height="34"/><text class="ac" x="281" y="158" text-anchor="middle">?</text>
<rect class="bxo" x="320" y="136" width="78" height="34"/><text x="359" y="158" text-anchor="middle">✓</text>
<rect class="bxa" x="398" y="136" width="78" height="34"/><text class="ac" x="437" y="158" text-anchor="middle">?</text>
<text class="s m" x="14" y="192">✓ watched</text><text class="s m" x="110" y="192">? unseen: the model must score it</text>
<rect class="bx" x="14" y="208" width="156" height="36" rx="5"/><text class="s" x="92" y="231" text-anchor="middle">input: (user, movie)</text>
<path class="la" d="M170,226 H186" marker-end="url(#b1501a)"/>
<rect class="bxa" x="188" y="208" width="120" height="36" rx="5"/><text class="s" x="248" y="231" text-anchor="middle">model → score</text>
<path class="la" d="M308,226 H324" marker-end="url(#b1501a)"/>
<rect class="bxo" x="326" y="208" width="150" height="36" rx="5"/><text class="s" x="401" y="231" text-anchor="middle">sort → homepage</text>
<text class="s m" x="14" y="268">Task type: ranking, not a yes/no classifier</text>
</svg>
<figcaption>The ML problem: score each unseen user-movie cell, sort the scores, and show the top ones on the homepage.</figcaption>
</figure>

Framework I use every time: What is **input**? What is **output**? Who **consumes** it? How **fast** do they need it? And question most people forget: what happens when model is **wrong**?

For StreamFlix, wrong prediction means user sees bad recommendation. Annoying, not catastrophic. For fraud detection system, wrong prediction means stolen money or blocked legitimate customer. Severity of being wrong shapes everything downstream — model complexity, threshold, human review. More on this when we walk through real system designs.

But first, need way to know whether system is good.

## Three Layers of Truth: Metrics That Matter

Early-career trap got me. I optimized recommendation model until **NDCG** — Normalized Discounted Cumulative Gain, metric measuring ranking quality by giving more credit to relevant items higher in list — looked fantastic on held-out data. Shipped it. Homepage click-through rate *dropped*. Model predicted what users watched in past very well, but surfaced things they would actually click going forward very badly.

Problem: three metric layers. They do not always agree.

First layer: **offline metrics** — measured on historical data before deployment. For StreamFlix: precision@k (of top k movies we recommend, how many did user actually watch?) or NDCG (how good is ranking order?). ML engineers care about these. Cheap to compute. Fast to iterate on.

Second layer: **online metrics** — measured on live traffic after deployment. Click-through rate. Watch-through rate. Session length. Product managers care about these. Need real deployment, so expensive to measure.

Third layer: **business metrics** — things keeping company alive. Revenue. Subscriber retention. Churn reduction. Executives care about these. Often lag by weeks or months.

Concrete with StreamFlix. Model gets perfect offline NDCG of 1.0 — perfectly predicts order of movies users watched in past. Great. Deploy it, keeps recommending "The Matrix" to everyone because most-watched movie in dataset. Bob clicks again because he liked it. Alice ignores because she already watched it. CTR goes up slightly (Bob clicked), subscriber retention tanks (Alice bored, cancels). Offline metric perfect. Business metric went wrong way.

Critical question separating good ML teams from great ones: **does improving offline metric actually improve online metric, which actually improves business metric?** You must validate each link in this chain with A/B tests. If NDCG goes up but CTR does not move, offline metric is lying. Proxy drifted from reality.

<figure class="dg">
<svg viewBox="0 0 470 262" role="img" aria-label="Three metric layers in a chain: offline, online, business. Each link must be checked with an A/B test. In the StreamFlix example NDCG is perfect but retention drops."><title>Three metric layers in a chain: offline, online, business. Each link must be checked with an A/B test. In the StreamFlix example NDCG is perfect but retention drops.</title><desc>Each layer is a proxy for the next one, so each link in the chain must be tested, not assumed.</desc>
<defs><marker id="b1501b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="20">Three layers of truth</text>
<rect class="bxa" x="12" y="34" width="132" height="54" rx="6"/><text class="h" x="78" y="56" text-anchor="middle">Offline</text><text class="s" x="78" y="76" text-anchor="middle">NDCG, prec@k</text>
<path class="la" d="M144,61 H166" marker-end="url(#b1501b)"/>
<rect class="bxa" x="168" y="34" width="132" height="54" rx="6"/><text class="h" x="234" y="56" text-anchor="middle">Online</text><text class="s" x="234" y="76" text-anchor="middle">CTR, watch rate</text>
<path class="la" d="M300,61 H322" marker-end="url(#b1501b)"/>
<rect class="bxa" x="324" y="34" width="132" height="54" rx="6"/><text class="h" x="390" y="56" text-anchor="middle">Business</text><text class="s" x="390" y="76" text-anchor="middle">retention</text>
<text class="s m" x="78" y="108" text-anchor="middle">ML engineers</text><text class="s m" x="78" y="126" text-anchor="middle">cheap, fast</text>
<text class="s m" x="234" y="108" text-anchor="middle">product managers</text><text class="s m" x="234" y="126" text-anchor="middle">needs a deploy</text>
<text class="s m" x="390" y="108" text-anchor="middle">executives</text><text class="s m" x="390" y="126" text-anchor="middle">lags weeks</text>
<path class="ln dash" d="M78,138 V146 H390 V138"/>
<text class="s ac" x="234" y="164" text-anchor="middle">check each link with an A/B test</text>
<text class="s m" x="12" y="186">StreamFlix example</text>
<rect class="bxo" x="12" y="194" width="132" height="34" rx="5"/><text class="s" x="78" y="216" text-anchor="middle">NDCG = 1.0</text>
<rect class="bx" x="168" y="194" width="132" height="34" rx="5"/><text class="s" x="234" y="216" text-anchor="middle">CTR up a bit</text>
<rect class="bxw" x="324" y="194" width="132" height="34" rx="5"/><text class="s" x="390" y="216" text-anchor="middle">retention drops</text>
<text class="s wa" x="234" y="252" text-anchor="middle">Offline perfect. Business went the wrong way.</text>
</svg>
<figcaption>Each layer is a proxy for the next one, so each link in the chain must be tested, not assumed.</figcaption>
</figure>

Which offline metrics best predict which online outcomes? Depends on domain, product, and user population. Nobody has universal formula. Test it.

Unsatisfying. Next hard question: do we even have data to build system?

## Where Signal Lives: Data Strategy

Before spending months of engineering, be brutally honest about three things. First: do we have enough data? If StreamFlix has three users and five movies, signal is too small for any model to learn from. Need critical mass. For recommendation systems, common rule: at least 10 interactions per user and 10 interactions per item before data becomes useful.

Second: is signal actually in data? Suppose StreamFlix only tracks which movies users clicked, not which ones they watched to completion. Clicks are noisy — people click things they end up hating. Train on click data, model learns clickbait, not quality. Signal we need (did user enjoy movie?) might not be in data we have.

Third: can organization act on predictions? If StreamFlix homepage is hardcoded and frontend team cannot add dynamic recommendations for six months, best model in world sits in warehouse.

Expand StreamFlix example. Suppose we now have 10,000 users and 2,000 movies. Enough data. But what data? We have **explicit signals** — ratings users gave (1 to 5 stars). High quality, but sparse. Most users rate fewer than 1% of movies. We also have **implicit signals** — what users watched, how much they watched, what they searched for, what they added to list. Noisier, but abundant.

User who watched 95% of movie probably liked it. User who quit after 8 minutes probably didn't. But user who watched 50%? Ambiguous. Maybe movie too long. Maybe they fell asleep. Maybe loved it but had to catch flight. Implicit signals are ambiguous. Interpreting them is more art than science.

Data strategy for StreamFlix: **data warehouse** (BigQuery or Snowflake-like) stores all historical user interactions — every watch, click, search, rating. Source of truth for training. **Streaming layer** (Kafka or Kinesis) captures real-time events — what user does now. **Data validation system** checks incoming data for anomalies — did watch-time column start emitting nulls because upstream service changed schema? If corruption reaches model, model learns garbage.

Cardinal rule: **data should be immutable and versioned**. If we cannot reproduce exact dataset model was trained on, we cannot debug model. Sounds obvious until 3 AM, model retrained overnight starts producing bizarre predictions, and nobody can tell you whether training data changed.

Data in place. Next question: what should model actually look at?

## Features: Compute Once, Serve Everywhere

Back to StreamFlix. Raw data: Alice watched "The Matrix" on Tuesday at 9 PM on her phone and finished 92% of it. Raw event log. Model does not see raw events. It sees **features** — engineered signals derived from raw data.

For Alice: total movies watched (2), average watch completion (88%), favorite genre (sci-fi, from history), days since last watch (3), typical watch time (evenings), device (mobile). For "The Matrix": average rating (4.2), total watches (847), genre (sci-fi/ action), release year (1999), trending score (watched a lot this week?). For pair Alice + "The Matrix": genre match (high — Alice likes sci-fi), collaborative signal (users similar to Alice watched this).

Problem that kept biting me: during **training**, I compute these features in batch pipeline — PySpark or SQL query over historical data. During **serving**, I need same features in real time — fast lookup when Alice opens app. If I write feature logic twice — once in PySpark for training, once in Java or Go for serving — they *will* diverge. Different null handling. Different float precision. Different timezone assumptions. Model sees different feature values in production than during training. This is **training-serving skew**. Silent killer of ML systems.

Fix: **feature store** — system that computes features in one place and serves them to both training and inference. Restaurant analogy: prep station. Chef doesn't chop onions during service — prep cook chops once, stores properly, both lunch and dinner service use same onions. Same computation, no divergence.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Before: feature logic is written twice, in PySpark for training and Java or Go for serving, and the values differ. After: one feature definition fills an offline store for training and an online store for serving."><title>Before: feature logic is written twice, in PySpark for training and Java or Go for serving, and the values differ. After: one feature definition fills an offline store for training and an online store for serving.</title><desc>Two codebases drift apart; a feature store computes each feature once and feeds both training and serving.</desc>
<defs><marker id="b1501c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1501d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Before: feature logic written twice</text>
<rect class="bx" x="14" y="50" width="110" height="60" rx="5"/><text class="s" x="69" y="84" text-anchor="middle">raw events</text>
<path class="ln" d="M124,72 L168,58" marker-end="url(#b1501c)"/>
<path class="ln" d="M124,90 L168,100" marker-end="url(#b1501c)"/>
<rect class="bxw" x="170" y="38" width="150" height="32" rx="5"/><text class="s" x="245" y="59" text-anchor="middle">PySpark → train</text>
<rect class="bxw" x="170" y="86" width="150" height="32" rx="5"/><text class="s" x="245" y="107" text-anchor="middle">Java/Go → serve</text>
<path class="ln" d="M320,54 L336,66" marker-end="url(#b1501c)"/>
<path class="ln" d="M320,102 L336,92" marker-end="url(#b1501c)"/>
<rect class="bxw" x="338" y="40" width="130" height="76" rx="5"/>
<text class="s wa" x="403" y="62" text-anchor="middle">values differ:</text>
<text class="s" x="403" y="82" text-anchor="middle">nulls, floats,</text>
<text class="s" x="403" y="100" text-anchor="middle">time zones</text>
<line class="gr" x1="14" y1="136" x2="466" y2="136"/>
<text class="h" x="14" y="162">After: feature store, one definition</text>
<rect class="bx" x="14" y="186" width="110" height="44" rx="5"/><text class="s" x="69" y="213" text-anchor="middle">raw events</text>
<path class="la" d="M124,208 H146" marker-end="url(#b1501d)"/>
<rect class="bxa" x="148" y="186" width="110" height="44" rx="5"/><text class="s" x="203" y="213" text-anchor="middle">1 definition</text>
<path class="la" d="M258,200 L278,190" marker-end="url(#b1501d)"/>
<path class="la" d="M258,216 L278,226" marker-end="url(#b1501d)"/>
<rect class="bxa" x="280" y="172" width="112" height="32" rx="5"/><text class="s" x="336" y="193" text-anchor="middle">offline store</text>
<rect class="bxa" x="280" y="212" width="112" height="32" rx="5"/><text class="s" x="336" y="233" text-anchor="middle">online store</text>
<path class="la" d="M392,188 H404" marker-end="url(#b1501d)"/>
<path class="la" d="M392,228 H404" marker-end="url(#b1501d)"/>
<rect class="bxo" x="406" y="172" width="62" height="32" rx="5"/><text class="s" x="437" y="193" text-anchor="middle">train</text>
<rect class="bxo" x="406" y="212" width="62" height="32" rx="5"/><text class="s" x="437" y="233" text-anchor="middle">serve</text>
<text class="s ok" x="14" y="272">Same values in training and serving: no skew</text>
</svg>
<figcaption>Two codebases drift apart; a feature store computes each feature once and feeds both training and serving.</figcaption>
</figure>

```python
# The feature store pattern: one computation, two access patterns

# TRAINING: fetch historical features with point-in-time correctness
# "What did Alice's features look like at 9 PM on Tuesday?"
training_df = feature_store.get_historical_features(
    entity_df=users_with_timestamps,
    features=[
        "user:movies_watched_30d",
        "user:avg_completion_rate",
        "user:favorite_genre",
        "item:avg_rating",
        "item:trending_score",
    ],
)

# SERVING: fetch latest feature values, low-latency lookup
# "What do Alice's features look like right now?"
online_features = feature_store.get_online_features(
    features=["user:movies_watched_30d",
              "user:avg_completion_rate"],
    entity_rows=[{"user_id": "alice_42"}],
)
# Same logic produced both. That's the whole point.
```

"Point-in-time correctness" in training path matters. When we build training data, we need Alice's features *as they were when she watched movie*, not her features today. If we use today's features to predict decision she made three months ago, we introduce **data leakage** — model looks unrealistically good offline because it peeks into future. Then it falls apart in production, where no future data exists. This one bit me. Debugging took days because offline metrics looked *amazing*.

Features ready. Next step: pick model.

## Choosing Your Weapon: Model Selection

This part tempts most people to start early. Models are exciting. But notice groundwork first. Model is chef. We built restaurant.

For StreamFlix, model selection starts with dumbest thing that could work. For recommendations, that is "show most popular movies." No ML required. This is **baseline**. Load-bearing infrastructure, not stepping stone. Fallback that keeps product running when fancy model crashes at 2 AM.

Next step: **collaborative filtering**. Users who watched similar movies to Alice probably share her taste. Compute similarity between user watch histories, recommend what similar users watched that Alice hasn't seen. Cheap to run. Surprisingly effective. In toy StreamFlix: Alice watched "The Matrix" and "Inception." Bob also watched "The Matrix." Bob somewhat similar to Alice. Bob watched "Toy Story." Maybe Alice likes "Toy Story" too.

When collaborative filtering hits ceiling — it struggles with new users who have no history, and with new movies nobody has watched yet — move to **learned ranking model**. It takes engineered features (user features, item features, pair features) and learns function predicting relevance. Gradient boosted tree like XGBoost is strong default for tabular features. **Two-tower neural network** — one tower encoding user, one encoding item, trained so dot product of embeddings predicts relevance — is industry workhorse for large-scale retrieval.

Key principle: **match model complexity to available data and serving constraints**. 500-million-parameter neural ranker is absurd for StreamFlix with 10,000 users. Logistic regression is probably too weak for Netflix with 200 million users. Right model is one where extra complexity stops improving metric that matters — online metric, not offline one.

Temptation for more complex model still trips me. Antidote: always have baseline deployed and running. If fancy model cannot clearly beat it on *business* metric, fancy model does not ship.

## The Training Pipeline

In Kaggle, training happens once. Download dataset. Run notebook. Submit predictions. Done. In production, training is **recurring pipeline** — infrastructure that runs on schedule, autonomously, while you sleep.

For StreamFlix, training pipeline might look like this: every night at midnight, scheduled job pulls last 90 days of user interactions from data warehouse, joins them with features from feature store (using point-in-time correctness), trains ranking model, evaluates it against held-out week, and — if evaluation passes quality gate — registers new model artifact in **model registry**.

Model registry matters. It is versioned catalog of every model artifact team has produced. Think of it as Git, but for trained models. Each entry records model version, training data version, hyperparameters, evaluation metrics, and who approved deployment. When production model starts behaving strangely, you can roll back to previous version in minutes because it sits in registry.

```python
# A training pipeline in pseudocode

def nightly_training_pipeline():
    # 1. Pull fresh training data
    train_data = warehouse.query(
        "SELECT * FROM interactions WHERE date > today - 90"
    )

    # 2. Join with features (point-in-time)
    features = feature_store.get_historical_features(train_data)

    # 3. Train
    model = RankingModel()
    model.fit(features, labels=train_data["watched"])

    # 4. Evaluate against held-out data
    metrics = evaluate(model, holdout_data)

    # 5. Quality gate — only register if it beats the current model
    if metrics["ndcg"] > current_production_model_ndcg * 0.98:
        registry.register(model, metrics=metrics, data_version="v42")
    else:
        alert_team("New model failed quality gate", metrics)
```

<figure class="dg">
<svg viewBox="0 0 480 478" role="img" aria-label="The nightly pipeline: job starts at midnight, pulls 90 days of data, joins features point-in-time, trains, evaluates on a held-out week, then a gate checks if NDCG is above 0.98 times production. Yes registers the model; no alerts the team."><title>The nightly pipeline: job starts at midnight, pulls 90 days of data, joins features point-in-time, trains, evaluates on a held-out week, then a gate checks if NDCG is above 0.98 times production. Yes registers the model; no alerts the team.</title><desc>Training is a scheduled pipeline; the quality gate decides if the new model reaches the registry or pages the team.</desc>
<defs><marker id="b1501e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1501f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1501g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Nightly training pipeline</text>
<rect class="bx" x="95" y="36" width="250" height="32" rx="5"/><text x="220" y="57" text-anchor="middle">midnight: job starts</text>
<path class="la" d="M220,68 V86" marker-end="url(#b1501e)"/>
<rect class="bxa" x="95" y="88" width="250" height="32" rx="5"/><text x="220" y="109" text-anchor="middle">pull 90 days from warehouse</text>
<path class="la" d="M220,120 V138" marker-end="url(#b1501e)"/>
<rect class="bxa" x="95" y="140" width="250" height="32" rx="5"/><text class="s" x="220" y="161" text-anchor="middle">join features, point-in-time</text>
<path class="la" d="M220,172 V190" marker-end="url(#b1501e)"/>
<rect class="bxa" x="95" y="192" width="250" height="32" rx="5"/><text x="220" y="213" text-anchor="middle">train ranking model</text>
<path class="la" d="M220,224 V242" marker-end="url(#b1501e)"/>
<rect class="bxa" x="95" y="244" width="250" height="32" rx="5"/><text x="220" y="265" text-anchor="middle">evaluate on held-out week</text>
<path class="la" d="M220,276 V294" marker-end="url(#b1501e)"/>
<polygon class="bx" points="100,336 220,296 340,336 220,376"/>
<text class="s" x="220" y="341" text-anchor="middle">NDCG > 0.98 × prod NDCG?</text>
<path class="lw" d="M340,336 H364" marker-end="url(#b1501f)"/>
<text class="s wa" x="352" y="326" text-anchor="middle">no</text>
<rect class="bxw" x="366" y="320" width="100" height="32" rx="5"/><text x="416" y="341" text-anchor="middle">alert team</text>
<path class="lo" d="M220,376 V406" marker-end="url(#b1501g)"/>
<text class="s ok" x="230" y="396">yes</text>
<rect class="bxo" x="95" y="408" width="250" height="34" rx="5"/><text x="220" y="430" text-anchor="middle">register in model registry</text>
<text class="s m" x="14" y="468">0.98 lets small offline noise pass; big drops alert</text>
</svg>
<figcaption>Training is a scheduled pipeline; the quality gate decides if the new model reaches the registry or pages the team.</figcaption>
</figure>

That 0.98 threshold in quality gate matters. We allow new model to be slightly worse on offline metric because offline metrics have noise. What we *won't* tolerate is significant regression. If new model is dramatically worse, something broke in data or training, and we want alert immediately — not after it serves bad recommendations to million users.

One more training trap: **experiment tracking**. When you run 50 experiments varying hyperparameters, feature sets, and model architectures, you need record of what you tried and what happened. MLflow and Weights & Biases are standard tools. Without them, you end up with folder of model files named `model_v2_final_FINAL_really_final.pkl`, and nobody can tell you which one is in production.

## Batch, Real-Time, or Both

Back to StreamFlix restaurant. Two ways to run kitchen.

First approach: chef cooks every possible dish in advance. At midnight, kitchen prepares personalized meals for every registered customer and stores them in walk-in refrigerator. When customer arrives next day, waiter opens fridge and pulls out pre-made plate. Fast service. Cheap to run. But if customer came from gym and wants something high-protein instead of pasta you pre-made twelve hours ago, bad luck. That is **batch serving**.

Second approach: chef cooks to order. Customer arrives, places order, and kitchen fires up. Food is fresh and personalized to moment. But customer waits, kitchen must be staffed at all times, and bills are higher. That is **real-time serving**.

For StreamFlix recommendation system, batch serving means precomputing "top 20 recommendations" for every user overnight and storing them in fast key-value store like Redis. When Alice opens app, we look up her precomputed list. Response time: under millisecond. Infrastructure cost: low — batch job runs during off-peak hours.

But batch breaks here. Alice watched "Interstellar" an hour ago. Her tastes shifted toward cerebral sci-fi. Batch recommendations were computed twelve hours ago, before she watched it. We still show same list. Recommendations are stale.

Real-time serving computes recommendations *when Alice opens app*. Server fetches latest features — including that she watched "Interstellar" an hour ago — runs ranking model, returns fresh recommendations. Response time: 50–200ms. Infrastructure: always-on model servers, feature store with low-latency online access, careful model optimization to stay within latency budget.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="A timeline: the batch job runs at midnight, Alice watches Interstellar eleven hours later, then opens the app. Batch serves a list made before the watch, in under 1 ms. Real-time fetches the latest features and returns a fresh list in 50 to 200 ms."><title>A timeline: the batch job runs at midnight, Alice watches Interstellar eleven hours later, then opens the app. Batch serves a list made before the watch, in under 1 ms. Real-time fetches the latest features and returns a fresh list in 50 to 200 ms.</title><desc>Batch is fast and cheap but cannot see what Alice did after midnight; real-time sees it but costs time and always-on servers.</desc>
<defs><marker id="b1501h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1501i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,60 H462"/>
<path class="ln" d="M40,54 V66 M425,54 V66 M460,54 V66"/>
<text class="s" x="40" y="46">batch job (00:00)</text>
<text class="s" x="425" y="46" text-anchor="end">watched Interstellar</text>
<text class="s" x="460" y="84" text-anchor="end">opens app</text>
<text class="s m" x="232" y="84" text-anchor="middle">11 h later</text>
<text class="s m" x="14" y="20">One hour after the watch, Alice opens the app</text>
<rect class="bx" x="14" y="102" width="140" height="44" rx="5"/><text x="84" y="120" text-anchor="middle">Batch</text><text class="s m" x="84" y="138" text-anchor="middle">list made 00:00</text>
<path class="ln" d="M154,124 H174" marker-end="url(#b1501h)"/>
<rect class="bx" x="176" y="102" width="140" height="44" rx="5"/><text x="246" y="120" text-anchor="middle">Redis lookup</text><text class="s ok" x="246" y="138" text-anchor="middle">&lt; 1 ms</text>
<path class="ln" d="M316,124 H330" marker-end="url(#b1501h)"/>
<rect class="bxw" x="332" y="102" width="136" height="44" rx="5"/><text x="400" y="120" text-anchor="middle">stale list</text><text class="s wa" x="400" y="138" text-anchor="middle">before the watch</text>
<rect class="bxa" x="14" y="166" width="140" height="44" rx="5"/><text x="84" y="184" text-anchor="middle">Real-time</text><text class="s m" x="84" y="202" text-anchor="middle">runs at open</text>
<path class="la" d="M154,188 H174" marker-end="url(#b1501i)"/>
<rect class="bxa" x="176" y="166" width="140" height="44" rx="5"/><text x="246" y="184" text-anchor="middle">latest features</text><text class="s m" x="246" y="202" text-anchor="middle">has the watch</text>
<path class="la" d="M316,188 H330" marker-end="url(#b1501i)"/>
<rect class="bxo" x="332" y="166" width="136" height="44" rx="5"/><text x="400" y="184" text-anchor="middle">fresh list</text><text class="s wa" x="400" y="202" text-anchor="middle">50–200 ms</text>
<text class="s m" x="14" y="240">Hybrid: batch narrows 10,000 → 500; real time ranks 500</text>
</svg>
<figcaption>Batch is fast and cheap but cannot see what Alice did after midnight; real-time sees it but costs time and always-on servers.</figcaption>
</figure>

For some problems, freshness is non-negotiable. Fraud detection at moment of credit card transaction. Content moderation before post goes live. Search ranking as user types. These need real-time inference. For others — weekly email of "movies you might like" — batch is more than sufficient.

Production reality: almost every system at scale uses **hybrid**. Computationally expensive first pass — candidate generation, where we narrow 10,000 movies to 500 possibilities — runs in batch. Lighter second pass — ranking those 500 by personalized relevance — runs in real time. Batch efficiency where freshness does not matter. Real-time precision where it does.

Netflix, YouTube, LinkedIn all run some version of this hybrid. First time learning it felt like cheating — pick one architecture, right? But pragmatism wins. Expensive computation (scanning millions of items) doesn't need to happen every request. Cheap computation (scoring 500 items) does. Split work where economics make sense.

Where draw batch-vs-real-time line? Ask: "If user's behavior changed five minutes ago, does prediction need to reflect that?" If yes, that component needs real-time. If not, batch is fine.

## The System That Eats Its Own Tail

This debt hides well. This one scared me most when I understood it.

StreamFlix deploys recommendation model. Model learned "The Matrix" is popular, recommends it to many users. Users click — partly interested, partly because top of page and they trust system. Click logged as positive interaction. Next night, model retrains and concludes "The Matrix" even more popular. Recommends more aggressively. More clicks. More training signal. Loop tightens.

Meanwhile, "Interstellar" — movie many users would love — never gets recommended. Not popular enough to surface in first round. Nobody clicks because nobody sees it. Model never learns users like it. Lives in recommendation graveyard.

This is **feedback loop**. Model predictions influence user behavior, which generates training data for next model version. System eats own tail. Result: rich-get-richer dynamic where popular items get more popular and niche items get buried — regardless of quality.

<figure class="dg">
<svg viewBox="0 0 460 340" role="img" aria-label="A loop: the model ranks The Matrix high, users click it, the click is logged as positive, the next retrain scores The Matrix higher. Interstellar is never shown, so it is never learned. Fix: exploration and diversity."><title>A loop: the model ranks The Matrix high, users click it, the click is logged as positive, the next retrain scores The Matrix higher. Interstellar is never shown, so it is never learned. Fix: exploration and diversity.</title><desc>The model's own picks become its next training data, so popular items grow and unseen items stay buried.</desc>
<defs><marker id="b1501j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="18" width="200" height="36" rx="6"/><text class="s" x="230" y="41" text-anchor="middle">model ranks Matrix high</text>
<rect class="bxa" x="290" y="110" width="160" height="44" rx="6"/><text class="s" x="370" y="128" text-anchor="middle">users click it</text><text class="s m" x="370" y="146" text-anchor="middle">(top of page)</text>
<rect class="bxa" x="130" y="184" width="200" height="36" rx="6"/><text class="s" x="230" y="207" text-anchor="middle">click logged as positive</text>
<rect class="bxa" x="10" y="110" width="160" height="44" rx="6"/><text class="s" x="90" y="128" text-anchor="middle">retrain next night</text><text class="s m" x="90" y="146" text-anchor="middle">Matrix scores higher</text>
<path class="lw" d="M330,36 Q370,36 370,108" marker-end="url(#b1501j)"/>
<path class="lw" d="M370,154 Q370,202 332,202" marker-end="url(#b1501j)"/>
<path class="lw" d="M130,202 Q90,202 90,156" marker-end="url(#b1501j)"/>
<path class="lw" d="M90,110 Q90,36 128,36" marker-end="url(#b1501j)"/>
<text class="s wa" x="230" y="136" text-anchor="middle">loop tightens</text>
<rect class="bxw" x="10" y="240" width="440" height="36" rx="6"/><text class="s" x="230" y="263" text-anchor="middle">Interstellar: never shown → no clicks → never learned</text>
<rect class="bxo" x="10" y="290" width="440" height="36" rx="6"/><text class="s" x="230" y="313" text-anchor="middle">Fix: 5–10% exploration, diversity, concentration alarm</text>
</svg>
<figcaption>The model's own picks become its next training data, so popular items grow and unseen items stay buried.</figcaption>
</figure>

Direct feedback loops: model predicts → user acts on prediction → model trains on action. **Indirect** feedback loops sneakier. StreamFlix has separate churn-risk model. Recommendation model shows popular content to keep engagement up. Churn model sees engaged users who watch popular content tend not to churn. Churn model tells product team: "everything fine." But under surface, users who prefer niche content quietly leaving because they never see anything they like. Recommendation model behavior infected churn model training data. Neither model flags problem.

Fixes not glamorous, but critical. First: **exploration traffic**. Reserve 5–10% of recommendations for random or diverse picks model wouldn't choose. Ensures unpopular items get exposure and model gets training signal on them. Second: **diversity injection**. After model ranks items, post-processing ensures final list not dominated by single genre or item. Third: **feedback loop metrics**. Track recommendation concentration. If top 1% of items get 90% of impressions, loop is tightening. Sound alarm.

Detecting indirect feedback loops is hard. No reliable way beyond careful logging and skeptical analysis. Best defense: assume they exist. Build monitoring that surfaces their effects.

## Patterns That Survived Production

Enough ML systems later, same architectural patterns recur. Not theoretical — survived real traffic, real failure modes, real cloud bills. Four matter most.

### Retrieve → Rank

Single most important pattern in production ML. We have been building toward it with StreamFlix all along.

Problem: StreamFlix has 2,000 movies. For each user, we want score for every movie. Ranking model uses 200 features per user-movie pair and takes about 0.1ms per prediction. Scoring all 2,000 movies takes 200ms. Right at edge of latency budget for real-time request. But if StreamFlix grows to 100,000 movies, scoring takes 10 seconds. Page never loads.

Solution: **don't score everything**. Split problem into two phases.

**Phase 1 — Retrieval**: Cheap, fast model narrows 100,000 movies to 500 candidates. Doesn't need precision — needs speed and high recall (should include most good movies, even if some bad ones too). Two-tower model works well: encode user as embedding, encode each item as embedding (pre-computed in batch), find 500 items closest to user embedding. This is **approximate nearest neighbor** (ANN) search. Libraries like FAISS and ScaNN do it in under 10ms over millions of items.

**Phase 2 — Ranking**: Apply expensive, feature-rich model to those 500 candidates. Full 200 features — user history, item metadata, context (time of day, device), cross-features (genre match, collaborative signals). Scoring 500 items at 0.1ms each = 50ms. Well within budget.

Often **Phase 3** people forget: **business rules**. After ranker scores items, apply constraints — diversity (don't show five sci-fi movies in row), freshness (include new releases), legal restrictions (age-gating), deduplication (don't show same movie twice). Host seating guests — chef picked dishes, host arranges dining experience.

Why split it? Running 200-feature neural ranker on 100,000 candidates would cost fortune per request. Retrieval stage makes ranking stage economically feasible. Whole trick.

<figure class="dg">
<svg viewBox="0 0 480 470" role="img" aria-label="A funnel: 100,000 movies go through retrieval with two-tower and ANN in under 10 ms to 500 candidates, then ranking at 0.1 ms each for 50 ms, then business rules, then the final list. Scoring all 100,000 would take 10 seconds."><title>A funnel: 100,000 movies go through retrieval with two-tower and ANN in under 10 ms to 500 candidates, then ranking at 0.1 ms each for 50 ms, then business rules, then the final list. Scoring all 100,000 would take 10 seconds.</title><desc>A cheap retrieval step cuts 100,000 items to 500, so the costly ranker fits the latency budget.</desc>
<text class="h" x="20" y="20">Retrieve → rank → rules</text>
<polygon class="bx" points="20,34 460,34 420,70 60,70"/><text x="240" y="57" text-anchor="middle">100,000 movies</text>
<rect class="bxa" x="60" y="78" width="360" height="36" rx="5"/><text class="s" x="240" y="101" text-anchor="middle">Retrieval: two-tower + ANN search, &lt; 10 ms</text>
<polygon class="bx" points="60,122 420,122 360,152 120,152"/><text x="240" y="142" text-anchor="middle">500 candidates</text>
<rect class="bxa" x="100" y="160" width="280" height="36" rx="5"/><text class="s" x="240" y="183" text-anchor="middle">Ranking: 500 × 0.1 ms = 50 ms</text>
<polygon class="bx" points="100,204 380,204 340,234 140,234"/><text x="240" y="224" text-anchor="middle">500 scored</text>
<rect class="bx" x="110" y="242" width="260" height="36" rx="5"/><text class="s" x="240" y="265" text-anchor="middle">Business rules: diversity, dedup</text>
<rect class="bxo" x="170" y="286" width="140" height="32" rx="5"/><text x="240" y="307" text-anchor="middle">final list</text>
<line class="gr" x1="20" y1="336" x2="460" y2="336"/>
<text class="h" x="20" y="360">Why not score everything?</text>
<text class="s" x="20" y="384">Score all: 100,000 × 0.1 ms</text>
<text class="s wa" x="460" y="384" text-anchor="end">= 10 s</text>
<rect class="bxw" x="20" y="392" width="440" height="18"/>
<text class="s" x="20" y="432">Retrieve + rank: &lt; 10 ms + 50 ms</text>
<text class="s ok" x="460" y="432" text-anchor="end">&lt; 60 ms</text>
<rect class="bxo" x="20" y="440" width="3" height="18"/>
<text class="s m" x="32" y="454">bar is too thin to see at this scale</text>
</svg>
<figcaption>A cheap retrieval step cuts 100,000 items to 500, so the costly ranker fits the latency budget.</figcaption>
</figure>

### Cascade: Cheap First, Expensive Last

Cascade pattern extends retrieve→rank idea to any system with series of increasingly expensive models, each filtering traffic for next. Think series of increasingly fine sieves. Coarse sieve is cheap and catches easy cases. Fine sieve is expensive and handles hard ones.

Content moderation is canonical example. Social media platform might process billions of posts per day. Running state-of-the-art transformer model on every post would require staggering compute. Instead:

```python
# Content moderation as a cascade of sieves

def moderate(content):
    # Sieve 1: keyword + hash matching (~0.1ms)
    # Catches known-bad content: blocklisted words, known
    # CSAM hashes, exact-match spam. Handles ~60% of violations.
    if keyword_and_hash_filter(content):
        return "BLOCKED"

    # Sieve 2: lightweight classifier (~5ms)
    # A small model (distilled BERT or logistic regression on
    # TF-IDF features). Handles another ~30% of violations.
    score = fast_classifier.predict(content)
    if score > 0.95:
        return "BLOCKED"
    if score < 0.05:
        return "APPROVED"

    # Sieve 3: heavy model for the ambiguous middle (~100ms)
    # Full transformer, possibly multimodal (text + image).
    # Only sees the ~10% of traffic that made it past the
    # first two sieves.
    score = deep_model.predict(content)
    if score > 0.7:
        return "HUMAN_REVIEW"
    return "APPROVED"
```

Result: 90% of traffic handled by cheap models. Expensive deep model processes hardest 10%. GPU bill drops order of magnitude while quality stays constant on cases that matter. Most ambiguous content — 2% where even deep model lacks confidence — goes to human reviewers. They make final call, and decisions feed next round of training data.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Content moderation cascade: sieve 1 keyword and hash at about 0.1 ms catches about 60 percent of violations; sieve 2 small classifier at about 5 ms catches about 30 percent more; sieve 3 deep model at about 100 ms sees about 10 percent of traffic; about 2 percent goes to human review."><title>Content moderation cascade: sieve 1 keyword and hash at about 0.1 ms catches about 60 percent of violations; sieve 2 small classifier at about 5 ms catches about 30 percent more; sieve 3 deep model at about 100 ms sees about 10 percent of traffic; about 2 percent goes to human review.</title><desc>Each sieve costs more per post but sees less traffic, so the expensive model only runs on the hard cases.</desc>
<defs><marker id="b1501k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Cheap sieves first, heavy model last</text>
<rect class="bxa" x="20" y="36" width="300" height="44" rx="5"/><text class="s" x="170" y="54" text-anchor="middle">Sieve 1: keyword + hash</text><text class="s m" x="170" y="72" text-anchor="middle">all posts · ~0.1 ms</text>
<text class="s ok" x="336" y="54">catches ~60%</text><text class="s m" x="336" y="72">of violations</text>
<path class="la" d="M170,80 V94" marker-end="url(#b1501k)"/>
<rect class="bxa" x="40" y="96" width="260" height="52" rx="5"/><text class="s" x="170" y="117" text-anchor="middle">Sieve 2: small classifier</text><text class="s m" x="170" y="137" text-anchor="middle">~5 ms · block &gt; 0.95</text>
<text class="s ok" x="336" y="117">catches ~30%</text><text class="s m" x="336" y="137">of violations</text>
<path class="la" d="M170,148 V166" marker-end="url(#b1501k)"/>
<rect class="bxw" x="70" y="168" width="200" height="52" rx="5"/><text class="s" x="170" y="189" text-anchor="middle">Sieve 3: deep model</text><text class="s m" x="170" y="209" text-anchor="middle">~100 ms each</text>
<text class="s wa" x="336" y="189">sees ~10%</text><text class="s m" x="336" y="209">of traffic</text>
<path class="la" d="M170,220 V238" marker-end="url(#b1501k)"/>
<rect class="bxo" x="110" y="240" width="120" height="44" rx="5"/><text class="s" x="170" y="258" text-anchor="middle">human review</text><text class="s m" x="170" y="276" text-anchor="middle">~2%</text>
<text class="s m" x="336" y="258">decisions become</text><text class="s m" x="336" y="276">new labels</text>
<text class="s m" x="20" y="308">~90% of traffic is handled by the cheap sieves</text>
</svg>
<figcaption>Each sieve costs more per post but sees less traffic, so the expensive model only runs on the hard cases.</figcaption>
</figure>

Sieve analogy: first sieve has big holes (catches obvious violations, lets rest through). Second has medium holes. Third has tiny holes. Each sieve more expensive to operate, but sees less traffic. Economics work.

### Shadow Mode: Test Before You Trust

Before promoting new model to production, run it in **shadow mode**. New model receives real traffic and makes real predictions, but predictions are *logged, not served*. Existing model still handles all users. Compare shadow model outputs against live model and ground truth.

Shadow mode is safer than A/B testing for initial deployment — zero users see bad predictions. Discover problems — latency spikes, edge case failures, unexpected output distributions — before any user affected. Only when shadow model proves itself across days of real traffic, promote it to small percentage of users for proper A/B test.

Back to restaurant: new chef prepares dishes alongside existing chef for week. New chef's food goes to tasting panel, not customers. Tasting panel approves, new chef starts serving few tables. Then more. Then all.

### Human-in-the-Loop: Know When to Defer

For high-stakes decisions — medical diagnoses, loan approvals, content moderation edge cases — model should not have final word. Route low-confidence predictions to human reviewers. Model handles 85% of cases where confidence is high. Humans handle rest. Not crutch — design choice that acknowledges limits of model training data.

Hard part: calibrating confidence threshold. Set it too high and humans drown in reviews. Set it too low and model makes confident-but-wrong calls on cases it should not touch. Threshold is knob you tune continuously based on cost of human review versus cost of wrong automated decision.

## Walking the Full Design: Four Real Systems

Everything built so far — problem formulation, metrics, data strategy, features, models, serving, feedback loops, patterns — comes together in complete system design. Four systems that recur in interviews and practice. For each, trace path from business problem to architecture.

### Recommendation System (StreamFlix)

We built this throughout. Tie it together.

**Business problem:** Users cannot find movies they like. Subscriber retention is dropping.

**ML formulation:** For each user, rank all unseen movies by predicted relevance. Show top 20 on homepage.

**Metrics:** Offline — NDCG@20 and Recall@50. Online — CTR on recommendations and watch completion rate. Business — subscriber retention and revenue per user.

**Architecture:** Hybrid batch + real-time. Candidate generation (two-tower model producing embeddings, ANN index for fast retrieval) runs in batch, refreshes every few hours. Ranking (feature-rich gradient boosted tree or neural ranker, 200+ features) runs real-time when user opens app. Business rules layer handles diversity and freshness. Feature store handles training-time and serving-time feature access, eliminating training-serving skew.

**Feedback loop defense:** 5% exploration traffic. Diversity injection in business rules layer. Weekly audit of impression concentration — if top 1% of movies receive more than 50% of impressions, exploration rate increases automatically.

**Fallback:** Ranking model down → serve batch-computed candidate list (stale but functional). Batch pipeline also failed → fall back to "most popular this week." Restaurant always has food — even from backup menu.

### Search Ranking

**Business problem:** Users search for movies but results are poor. "Action movies with robots" returns irrelevant results.

**ML formulation:** Given query and corpus of movies, rank movies by relevance to query.

Search ranking adds new stage: **query understanding**. Before retrieval, understand what user means. "Action movies with robots" → intent: genre=action, theme=robots. Misspelled queries need correction. Ambiguous queries ("The Ring" — horror movie or jewelry?) need disambiguation. Often separate NLP model or heuristic set enriches raw query before retrieval.

**Architecture:** Query understanding → retrieval (BM25 keyword matching + dense retrieval using query and movie embeddings) → ranking (learned ranker using query features, movie features, click-through signals) → re-ranking (personalization layer adjusting for specific user taste). Each stage is finer sieve — same cascade principle.

**Key metric subtlety:** In search, user tells you what they want (query), unlike recommendations where you guess. Feedback signal richer — click on result #5 implies results #1–#4 were less relevant. This pairwise signal is gold for training **learning-to-rank** models, which train on document pairs rather than individual relevance scores.

### Fraud Detection

**Business problem:** Fraudulent transactions cost platform $150 on average (chargebacks plus investigation). False positives cost $5 (support tickets plus lost goodwill).

**ML formulation:** For each transaction, predict probability of fraud. Block or flag high-probability transactions before payment authorization.

Fraud has fundamental challenge StreamFlix doesn't: **delayed labels**. User watches movie → know immediately if they liked it (did they finish?). Transaction happens → don't know it's fraudulent until chargeback arrives, days to weeks later. Model decides in 100ms, ground truth takes 14 days to materialize. Training on incomplete labels is tricky. Some "not fraud" labels today become fraudulent next week.

**Architecture:** Real-time serving non-negotiable — block fraud *before* payment goes through. Cascade: rules engine catches obvious cases (blocked IPs, impossible shipping addresses, velocity limits like "5 purchases in 2 minutes from same card"), lightweight gradient boosted tree handles 85% of remaining traffic, deep model handles hardest 5%. Fallback: model server unresponsive → rules engine takes over alone. Higher false positives, but no missed fraud.

**Feature strategy:** Mix of precomputed user-level features in feature store (purchase history, device fingerprints, transactions in last hour) and transaction-level features computed at request time (amount, merchant category, time of day). Velocity features — "how many purchases has this card made in last 10 minutes?" — most predictive and hardest to compute real-time. Require streaming aggregation system maintaining running counts and sums over sliding time windows.

**Training:** Daily retraining on rolling 90-day window with staggered labeling pipeline. Transactions with no chargeback after 7 days provisionally labeled "not fraud." As chargebacks arrive over following weeks, labels corrected, model retrains with updated ground truth.

### Content Moderation

**Business problem:** Harmful content (hate speech, violence, spam) damages user trust and creates legal liability. Platform processes millions of posts per day.

**ML formulation:** For each piece of content (text, image, or video), predict probability that it violates platform policy. Block, flag for review, or approve.

Content moderation hard for three reasons. First, **multimodal** — benign image with hateful overlaid text, or video fine in first 30 seconds and violent in last 10. Model must understand multiple modalities and interactions. Second, **adversarial** — bad actors actively evade detection by misspelling slurs, using code words, modifying images to defeat classifiers. Model plays game against opponents who adapt. Third, **context matters enormously** — word "kill" means very different things in "I'd kill for a pizza" versus direct threat.

**Architecture:** Cascade pattern — keyword/hash filter → lightweight text/image classifier → heavy multimodal transformer → human review. Human reviewers serve dual purpose: handle edge cases *and* generate labeled training data improving model over time. Feedback loop working *in our favor* — every human decision makes automated system better.

**Key design choice:** Content moderation has asymmetric cost structure. Missing harmful content (false negative) causes real-world harm and legal liability. Over-blocking (false positive) frustrates users but less dangerous. Asymmetry pushes thresholds toward higher recall (catch more bad content) at expense of precision (some good content flagged). Human review layer absorbs resulting false positives.

## The Flywheel

ML systems aren't ship-and-forget. Best ones create flywheel: deploy model → collect user interactions → use interactions to improve features and labels → retrain better model → deploy → collect more. Each cycle makes system smarter. Data moat deepens.

At StreamFlix: V1 launches with collaborative filtering. Users click recommendations, generating engagement data. Data reveals patterns V1 couldn't capture — maybe users watching documentaries on weekday evenings prefer different genres on weekends. V2 adds time-of-day features and more expressive model. Better recommendations → higher engagement → more data → V3.

Flywheel is why V1 doesn't need perfection. Good enough to generate useful data. Data makes V2 better. V2 generates better data. Repeat.

This also explains why monitoring matters. If you don't measure how V1 performs in production — which recommendations get clicked, which get ignored, where users bounce — no data to build V2 from. Monitoring layer isn't overhead. It's engine of improvement.

## Recall
1. What five questions does the framework ask when you turn a business problem into an ML problem?
2. Name the three layers of metrics and who cares about each.
3. What is training-serving skew, and what fixes it?
4. Why split recommendation into retrieve and rank?

<details><summary>Answers</summary>

1. What is the input? What is the output? Who consumes it? How fast do they need it? What happens when the model is wrong?
2. Offline metrics (ML engineers, e.g. NDCG, precision@k), online metrics (product managers, e.g. CTR, watch-through rate), and business metrics (executives, e.g. revenue, retention, churn).
3. Feature logic written twice (training and serving) diverges, so the model sees different values in production. A feature store computes features in one place and serves both training and inference.
4. Scoring every item with the expensive ranker is too slow and costly. A cheap retrieval model (two-tower plus ANN search) narrows to about 500 candidates, then the feature-rich ranker scores only those, then business rules apply.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [12 MLOps · Full syllabus](../syllabus/12-mlops.html)
