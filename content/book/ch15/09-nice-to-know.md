# Nice to Know

## Idea
Some production ML problems are not about models at all: hidden debt, bad data that spreads, feedback loops, regulation, carbon cost and team shape. This section gives a short tour so they do not surprise you.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Production ML realities; Technical debt glue code, pipeline jungles, config; Data cascades; Feedback loops filter bubbles; AI Incident Database; Chaos engineering; ...
  A["Production ML realities"] --> B["Technical debt<br/>glue code, pipeline jungles, config"]
  A --> C["Data cascades"]
  A --> D["Feedback loops<br/>filter bubbles"]
  A --> E["AI Incident Database"]
  A --> F["Chaos engineering"]
  A --> G["Carbon cost"]
  A --> H["Regulation<br/>EU AI Act, FDA SaMD"]
  A --> I["Team anti-patterns"]
  A --> J["Build vs buy"]
```

I avoided these topics for while. Each felt like someone else's job: technical debt for platform team, regulations for legal, carbon footprint for policy. Then I spent year shipping models to production, and every one hit me personally. Here dive.

Unglamorous production ML realities. These do not show up in model architecture papers, but they decide whether system survives real world. Silent technical debt. Data errors compounding like interest. Feedback loops going haywire. Regulations reshaping what you can build. Team dynamics that can sink project faster than any bug.

## ML Technical Debt

In 2015, Google team published "Hidden Technical Debt in Machine Learning Systems." It became one of most cited papers in ML engineering. Not because it introduced new algorithm. Because it named thing everyone felt. Central diagram blunt: "ML Code" is tiny black rectangle inside massive system of configuration, data collection, feature extraction, serving infrastructure, and monitoring. Model code — thing everyone obsesses over — is smallest piece.

Make this concrete. Imagine building fraud detection system at mid-size fintech company. You start with notebook, clean dataset, and XGBoost model at 0.96 AUC. Beautiful. Ship it. Six months later, system is different beast.

First debt type: **glue code**. Duct tape for system. Fraud model does not live alone. It pulls features from transaction database, calls external IP geolocation API, reads from feature store another team maintains, and pushes predictions into downstream rules engine. These systems do not speak same language. So you write glue: converters, adapters, serializers, retry logic. In fraud system, you end up with roughly 2,000 lines of model code and 15,000 lines of glue. Sculley paper found this ratio typical. Often worse.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The ML code is a small box in the middle of a large system of data collection, feature extraction, configuration, glue code, serving and monitoring. In the fraud system, model code is 2,000 lines and glue is 15,000 lines."><title>The ML code is a small box in the middle of a large system of data collection, feature extraction, configuration, glue code, serving and monitoring. In the fraud system, model code is 2,000 lines and glue is 15,000 lines.</title><desc>The model is a small part of a production ML system; most code is glue and plumbing around it.</desc>
<text class="h" x="16" y="22">ML code is the small box</text>
<rect class="bx dash" x="16" y="34" width="448" height="160" rx="8"/>
<rect class="bx" x="28" y="46" width="130" height="40" rx="4"/><text class="s" x="93" y="70" text-anchor="middle">data collection</text>
<rect class="bx" x="168" y="46" width="150" height="40" rx="4"/><text class="s" x="243" y="70" text-anchor="middle">feature extraction</text>
<rect class="bx" x="328" y="46" width="124" height="40" rx="4"/><text class="s" x="390" y="70" text-anchor="middle">configuration</text>
<rect class="bxw" x="28" y="96" width="180" height="40" rx="4"/><text class="s" x="118" y="120" text-anchor="middle">glue code</text>
<rect class="bxa" x="226" y="101" width="74" height="30" rx="4"/><text class="s" x="263" y="121" text-anchor="middle">ML code</text>
<rect class="bx" x="318" y="96" width="134" height="40" rx="4"/><text class="s" x="385" y="120" text-anchor="middle">serving infra</text>
<rect class="bx" x="28" y="146" width="200" height="38" rx="4"/><text class="s" x="128" y="169" text-anchor="middle">monitoring</text>
<rect class="bx" x="238" y="146" width="214" height="38" rx="4"/><text class="s" x="345" y="169" text-anchor="middle">data pipelines</text>
<text class="h" x="16" y="224">Fraud system, lines of code</text>
<text class="s" x="16" y="252">model</text>
<rect class="bxa" x="80" y="240" width="40" height="16"/>
<text class="s" x="128" y="253">2,000</text>
<text class="s" x="16" y="282">glue</text>
<rect class="bxw" x="80" y="270" width="300" height="16"/>
<text class="s" x="388" y="283">15,000</text>
</svg>
<figcaption>The model is a small part of a production ML system; most code is glue and plumbing around it.</figcaption>
</figure>

Second type: **pipeline jungles**. Over months, fraud system grows data pipelines: one for real-time transaction features, one for nightly historical aggregates, one for external enrichment data, one colleague wrote for holiday edge case and never removed. Each pipeline has own schedule, own failure modes, own hidden assumptions about data format. Nobody holds complete mental model. One Tuesday, nightly aggregate job runs 20 minutes late. Three downstream pipelines consume stale data. Nobody notices for week.

Then **configuration debt**. Fraud model has dozens of parameters outside code: feature thresholds, sampling rates, model version pointers, serving timeouts, fallback logic. These rarely get code-level rigor. No code review. No version control. Sometimes no documentation. Paper points out single misconfigured threshold can silently degrade model performance by 20% and stay hidden for months, because nobody monitored config values themselves.

First time I read that paper, I thought it exaggerated. Then I inherited production ML system and found configuration files untouched for two years, still pointing to renamed feature store column. Model kept running, pulled zeros for that feature, compensated with other signals. Technical debt is not dramatic. It is quiet.

Uncomfortable takeaway: ML technical debt does not come from carelessness. It comes from doing what feels rational now — shipping fast, reusing what exists, deferring cleanup. Debt compounds not with time alone, but with number of interacting systems. In production ML, everything interacts with everything.

## Data Cascades

If technical debt is slow rot of code and configuration, data cascades are slow rot of thing code operates on. In 2021, Sambasivan and colleagues at Google interviewed 53 ML practitioners across high-stakes domains: healthcare, agriculture, conservation. They coined **data cascades**: compounding events where data quality issues in one stage propagate and amplify through later stages, creating problems hard to trace back to origin.

Paper title says whole thing: "Everyone wants to do the model work, not the data work."

Back to fraud detection system. Suppose ingested transaction data has subtle issue: in certain European countries, currency field sometimes arrives as empty string instead of ISO currency code. Maybe 0.3% of transactions. Data pipeline fills default — USD. Now feature computing "transaction amount relative to average for this currency" is slightly wrong for those transactions. Not catastrophic. Wrong enough for model to learn subtle bias: European transactions look slightly more fraudulent than they are, because amounts look anomalous against wrong currency baseline.

That 0.3% raw-data error cascades through feature engineering, training, and prediction. Six months later, European fraud analysts notice model flags their region too often. They file ticket. Engineer investigates. Three weeks later, someone traces it to that currency default. Original data-quality issue stayed invisible — no test, no monitor, no dashboard caught it — because value was technically valid.

<figure class="dg">
<svg viewBox="0 0 480 378" role="img" aria-label="A data cascade: 0.3 percent of rows have an empty currency, filled as USD; the currency-relative amount feature is wrong; training learns that European transactions look risky; the model flags Europe too often; analysts notice six months later and tracing back takes three weeks."><title>A data cascade: 0.3 percent of rows have an empty currency, filled as USD; the currency-relative amount feature is wrong; training learns that European transactions look risky; the model flags Europe too often; analysts notice six months later and tracing back takes three weeks.</title><desc>A tiny raw-data error passes every check and grows through features, training and predictions before anyone sees it.</desc>
<defs><marker id="b1509a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1509b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">A data cascade grows stage by stage</text>
<rect class="bx" x="110" y="40" width="160" height="38" rx="6"/><text class="s" x="190" y="64" text-anchor="middle">0.3%: currency empty</text>
<path class="lw" d="M190,78 V94" marker-end="url(#b1509a)"/>
<rect class="bxw" x="88" y="96" width="204" height="38" rx="6"/><text class="s" x="190" y="120" text-anchor="middle">filled with USD</text>
<path class="lw" d="M190,134 V150" marker-end="url(#b1509a)"/>
<rect class="bxw" x="66" y="152" width="248" height="38" rx="6"/><text class="s" x="190" y="176" text-anchor="middle">feature: amount vs avg wrong</text>
<path class="lw" d="M190,190 V206" marker-end="url(#b1509a)"/>
<rect class="bxw" x="44" y="208" width="292" height="38" rx="6"/><text class="s" x="190" y="232" text-anchor="middle">training learns a bias</text>
<path class="lw" d="M190,246 V262" marker-end="url(#b1509a)"/>
<rect class="bxw" x="22" y="264" width="336" height="38" rx="6"/><text class="s" x="190" y="288" text-anchor="middle">Europe flagged too often</text>
<path class="ln dash" d="M358,283 H430 V59 H272" marker-end="url(#b1509b)"/>
<text class="s m" x="440" y="150">trace</text>
<text class="s m" x="440" y="166">back:</text>
<text class="s m" x="440" y="182">3 wk</text>
<text class="s wa" x="16" y="328">found 6 months later, by users</text>
<text class="s m" x="16" y="348">The value was valid, so no test or monitor caught it.</text>
<text class="s m" x="16" y="368">92% of interviewed practitioners saw cascades.</text>
</svg>
<figcaption>A tiny raw-data error passes every check and grows through features, training and predictions before anyone sees it.</figcaption>
</figure>

Sambasivan study found 92% of interviewed practitioners had seen data cascades. Not once. Repeatedly. Cascades were usually discovered late, often by downstream users noticing model behavior "felt off." Median time from cascade start to discovery: weeks to months.

Deeper problem is cultural. Study found persistent hierarchy in ML teams: data work — collection, cleaning, labeling, validation — gets treated as lower-status work. "Real" work is architecture and training. So people closest to data-quality issues often lack power to delay launch over data concern. I have watched this happen: data engineer flags inconsistent labels, gets told "we'll clean it up in v2," and v2 never comes because model is already in production and making money.

This is not technology problem. It is values problem. It shows up in hiring too: teams interview for months to find right senior researcher, then hand data labeling to cheapest vendor they can find.

## Feedback Loops Gone Wrong

Feedback loop in ML happens when model predictions shape data future model versions train on. Best case: virtuous cycle — data flywheel from earlier in chapter. Worst case: model reinforces own mistakes until they become self-fulfilling prophecies.

Most chilling example: **predictive policing**. Model trains on historical arrest data to predict where crime will occur. Police go to predicted locations. More arrests happen there — not necessarily because more crime happens there, but because more officers are looking. New arrest data confirms model predictions, so next version doubles down on those neighborhoods. Cycle accelerates. Whole communities get locked into over-policing loop created not by true crime patterns, but by historical enforcement bias baked into training data.

This is not hypothetical. 2016 study ran predictive policing algorithm on Oakland, California arrest data and found system would repeatedly send officers to predominantly Black and low-income neighborhoods, not because crime rates were objectively higher, but because those neighborhoods had historically heavier police presence — and therefore more documented incidents.

Recommendation systems have milder but pervasive version of same problem. Consider music streaming platform. User listens to jazz track once, maybe by accident. Recommender notices and suggests more jazz. User sees jazz everywhere and plays another track — maybe from curiosity, maybe because little else shows up. Recommender reads this as strong signal. Within weeks, whole feed is jazz. Actual taste did not change, but recommendation profile got trapped in **filter bubble** — self-reinforcing loop where system suggestions shape behavior system later measures.

YouTube's recommendation algorithm faced scrutiny for more dangerous version. Users who watched one mildly political video got recommended increasingly extreme content, because extreme content drove higher engagement, and higher engagement confirmed recommendation. Algorithm was not designed to radicalize anyone. It was designed to maximize watch time. Radicalization turned out to work for that objective.

Fraud system is not immune. Suppose model aggressively flags certain transaction patterns, and human reviewers — trusting model — confirm those flags at high rate. Model learns those patterns really are fraudulent, because predictions keep getting confirmed, and flags them even harder next cycle. Meanwhile, patterns model misses never get reviewed, never get labeled as fraud, and never enter training data. Model grows blind spots it cannot correct, because it never sees own mistakes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A feedback loop: the model flags a pattern, reviewers confirm the flags, the confirmed cases become fraud labels, retraining makes the model flag the pattern harder. Patterns the model misses are never reviewed, never labelled, and never reach training data."><title>A feedback loop: the model flags a pattern, reviewers confirm the flags, the confirmed cases become fraud labels, retraining makes the model flag the pattern harder. Patterns the model misses are never reviewed, never labelled, and never reach training data.</title><desc>Confirmed flags feed back as labels and strengthen the model's habits, while the cases it misses never come back to teach it.</desc>
<defs><marker id="b1509c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1509d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The model grades its own homework</text>
<rect class="bxa" x="16" y="40" width="180" height="44" rx="6"/><text class="s" x="106" y="67" text-anchor="middle">model flags pattern</text>
<rect class="bx" x="284" y="40" width="180" height="44" rx="6"/><text class="s" x="374" y="67" text-anchor="middle">reviewers confirm</text>
<rect class="bx" x="284" y="146" width="180" height="44" rx="6"/><text class="s" x="374" y="173" text-anchor="middle">labelled as fraud</text>
<rect class="bxw" x="16" y="146" width="180" height="44" rx="6"/><text class="s" x="106" y="173" text-anchor="middle">retrain: flag harder</text>
<path class="la" d="M196,62 H282" marker-end="url(#b1509c)"/>
<path class="la" d="M374,84 V144" marker-end="url(#b1509c)"/>
<path class="la" d="M284,168 H198" marker-end="url(#b1509c)"/>
<path class="la" d="M106,146 V86" marker-end="url(#b1509c)"/>
<text class="s ac" x="240" y="122" text-anchor="middle">self-confirming</text>
<line class="gr" x1="16" y1="210" x2="464" y2="210"/>
<text class="s" x="16" y="236">missed pattern</text>
<path class="lw" d="M124,232 H146" marker-end="url(#b1509d)"/>
<text class="s" x="150" y="236">never reviewed</text>
<path class="lw" d="M258,232 H280" marker-end="url(#b1509d)"/>
<text class="s" x="284" y="236">never labelled</text>
<text class="s wa" x="16" y="270">blind spot: the model never sees its own mistakes</text>
</svg>
<figcaption>Confirmed flags feed back as labels and strengthen the model's habits, while the cases it misses never come back to teach it.</figcaption>
</figure>

I am still building intuition for how to detect feedback loops before damage starts. Honest answer: most organizations find them only after visible break — news article, customer complaint, or internal audit showing bias compounded for months.

## The AI Incident Database

ML systems fail in real world with depressing reliability. Strange part: for most of field's history, there was no systematic way to learn from those failures. Aviation has NTSB. Medicine has adverse event reporting. Software engineering has post-mortems. ML had blog posts and Twitter threads.

**AI Incident Database** (AIID), maintained by Partnership on AI, was built to fill that gap. It is public, searchable collection of incidents where AI systems caused or contributed to real-world harm. Anyone can submit incident. Editors review and categorize each entry with metadata: type of harm, domain, technology involved, affected population.

Some entries are famous. COMPAS recidivism prediction system — risk scoring tool used in American criminal justice system — systematically rated Black defendants as higher risk than they were, and white defendants as lower risk. Amazon built resume screening tool that learned to penalize applications containing word "women's" — as in "women's chess club" — because training data came from decade of hiring skewed heavily male. Apple's credit card algorithm offered women lower credit limits than their husbands, even when women had higher credit scores.

AIID matters not because individual stories are new — press covered many of them. Value is aggregate. Browse hundreds of incidents, and patterns appear. Common failure mode: model trains on historical data, inherits historical bias, gets deployed at scale, and amplifies bias in ways developers did not expect. Another pattern: system looks good in testing, then hits edge cases in real world missing from training or evaluation data.

Database also shows how long incidents stay hidden — often months or years. It shows who lacks power to report them. People most affected are often least empowered. Criminal defendants do not file bug reports against sentencing algorithms.

Spending hour in AIID is sobering. Not because failures are exotic. Because hindsight makes them look predictable. Many could have been caught with more diverse evaluation, more domain expertise in room, or more attention to who system was deployed on instead of who system was built for.

## Chaos Engineering for ML

Netflix broke things on purpose and called it engineering. In early 2010s, they built Chaos Monkey — tool that randomly terminates production servers to verify system can handle loss. Philosophy: if system cannot tolerate expected failures, better learn on Tuesday morning than during holiday traffic spike.

ML systems have own failure modes, and most are subtler than server outage. What happens to fraud detection system when feature store returns stale data? When model serving endpoint is 500ms slower than usual? When new deployment gets input data with slightly different schema? When third-party API providing enrichment features goes offline?

Chaos engineering for ML means injecting these failures in controlled conditions and watching result. Netflix extended its tools — ChAP (Chaos Automation Platform) and FIT (Failure Injection Testing) — to systems supporting recommendation models. They do not only test "does server stay up?" They test "when primary recommendation model is unavailable, does system gracefully fall back to simpler baseline model, and what is user impact?"

Practice follows structured loop. First, define steady state — maybe "99.9% of recommendation requests complete in under 100ms." Then hypothesize failure: "If primary model server goes down, fallback model will serve within 200ms." Inject failure. Measure result. If reality does not match hypothesis, you found vulnerability before users did.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Chaos engineering loop: define steady state such as 99.9 percent of requests under 100 ms; hypothesize that if the primary model fails the fallback serves within 200 ms; inject the failure; measure; compare. A mismatch is a vulnerability found before users find it."><title>Chaos engineering loop: define steady state such as 99.9 percent of requests under 100 ms; hypothesize that if the primary model fails the fallback serves within 200 ms; inject the failure; measure; compare. A mismatch is a vulnerability found before users find it.</title><desc>Break one thing on purpose under watch, and compare what happens with what you expected.</desc>
<defs><marker id="b1509e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1509f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Chaos engineering loop</text>
<rect class="bxa" x="16" y="40" width="200" height="56" rx="6"/>
<text x="28" y="62">1. steady state</text><text class="s m" x="28" y="84">99.9% under 100 ms</text>
<rect class="bxa" x="264" y="40" width="200" height="56" rx="6"/>
<text x="276" y="62">2. hypothesis</text><text class="s m" x="276" y="84">fallback in 200 ms</text>
<rect class="bxw" x="264" y="140" width="200" height="56" rx="6"/>
<text x="276" y="162">3. inject failure</text><text class="s m" x="276" y="184">kill primary model</text>
<rect class="bxa" x="16" y="140" width="200" height="56" rx="6"/>
<text x="28" y="162">4. measure</text><text class="s m" x="28" y="184">latency, user impact</text>
<path class="la" d="M216,68 H262" marker-end="url(#b1509e)"/>
<path class="la" d="M364,96 V138" marker-end="url(#b1509e)"/>
<path class="la" d="M264,168 H218" marker-end="url(#b1509e)"/>
<path class="la" d="M116,196 V226" marker-end="url(#b1509e)"/>
<rect class="bx" x="40" y="228" width="152" height="36" rx="18"/>
<text class="s" x="116" y="251" text-anchor="middle">matches?</text>
<path class="lw" d="M192,246 H262" marker-end="url(#b1509f)"/>
<text class="s wa" x="227" y="238" text-anchor="middle">no</text>
<rect class="bxw" x="264" y="226" width="200" height="40" rx="6"/>
<text class="s" x="364" y="251" text-anchor="middle">vulnerability found</text>
<text class="s ok" x="16" y="290">yes: confidence in the fallback</text>
</svg>
<figcaption>Break one thing on purpose under watch, and compare what happens with what you expected.</figcaption>
</figure>

For fraud system, this might look like: deliberately feeding model batch of transactions with missing features to confirm fallback logic activates correctly. Or throttling model serving endpoint to simulate network degradation and verifying system queues transactions for review instead of silently dropping them. Or deploying model version with corrupted weights to verify health check catches it before any predictions are served.

Most ML teams I talk to do none of this. They test that model works. They do not test what happens when it fails. Gap between those two is where production incidents live.

## The Carbon Cost of ML

In 2019, Strubell and colleagues at UMass Amherst put hard numbers on something field already felt uneasy about. Training one large NLP model — Transformer with architecture search — produced roughly 284 tonnes of CO₂ equivalent. About five times lifetime emissions of average American car, including manufacturing.

Those numbers came from 2019. Models got larger after that.

Carbon cost of ML has two sources: training and inference. Training gets headlines. Inference is quieter and often larger. Model trains once — or retrains weekly — but serves predictions millions of times per day, every day, for years. Aggregate inference energy across fleet of models often exceeds training cost by order of magnitude.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Sketch of total energy over time. Training adds a big step at the start and small steps for each retrain. Inference adds energy every day and its total grows past training."><title>Sketch of total energy over time. Training adds a big step at the start and small steps for each retrain. Inference adds energy every day and its total grows past training.</title><desc>Training is a one-time spike, but inference runs every day and over time often uses far more energy.</desc>
<text class="h" x="16" y="22">Training once vs serving every day (sketch)</text>
<path class="ln" d="M60,36 V210 H462"/>
<text class="s m" x="52" y="50" text-anchor="end">CO₂</text>
<path class="la" d="M60,210 V150 H140 V144 H220 V138 H300 V132 H380 V126 H450"/>
<text class="s ac" x="70" y="132">train, then retrain</text>
<path class="lw" d="M60,210 L450,48"/>
<text class="s wa" x="440" y="44" text-anchor="end">inference</text>
<text class="s wa" x="300" y="176">50M predictions a day</text>
<text class="s wa" x="300" y="194">add up</text>
<text class="s m" x="462" y="228" text-anchor="end">months →</text>
<text class="s m" x="16" y="252">Measure both: CodeCarbon, carbon-aware scheduling.</text>
</svg>
<figcaption>Training is a one-time spike, but inference runs every day and over time often uses far more energy.</figcaption>
</figure>

For fraud system, this is not abstract. Suppose model processes 50 million transactions per day. Each inference uses fraction of GPU-second, but multiplied by 50 million, that becomes real energy. Add nightly retraining, data pipelines, feature computation, and monitoring infrastructure. Total energy footprint becomes much larger than model training alone.

Tools like **CodeCarbon** — Python library estimating CO₂ emissions of compute — and **ML CO2 Impact** — web calculator — let you measure this. **Carbon-aware scheduling** goes further: run training when electrical grid near data center draws more from renewable sources. Training at 2 AM in wind-powered region produces meaningfully less carbon than training at 6 PM in region relying on natural-gas peakers.

My thinking changed here. Few years ago, I filed "ML carbon footprint" under "not my problem." Then I saw numbers for production system I owned, and total annual compute bill — rough proxy for energy use — was four times higher than I expected. Most of that came from inference, not training. Nobody had added it up before, because nobody asked.

Field is slowly moving toward papers reporting not only accuracy, but also compute cost and estimated emissions. Similar to drug trials reporting not only efficacy, but also side effects. Question is not only whether model is accurate. Question is whether accuracy is worth cost.

## The Regulatory Landscape

For most of ML history, regulatory environment was basically "ship whatever you want and hope for best." That era is ending. Two frameworks are reshaping production ML now. Understanding them is not optional. It is prerequisite for building systems that do not drag you or company into legal trouble.

**EU AI Act**, formally adopted in 2024, classifies AI systems into four risk tiers. Top tier: **unacceptable risk** — systems banned outright. These include government social scoring, real-time biometric surveillance in public spaces with narrow exceptions, manipulation of vulnerable populations, and some forms of predictive policing. If system lands here, there is no compliance path. Do not build it.

Next tier is **high risk**. Most production ML teams need to care here. High-risk systems include AI used in hiring, credit scoring, education, law enforcement, critical infrastructure, and medical devices. If fraud detection system makes automated decisions about access to financial services, it likely qualifies. High-risk systems face mandatory requirements: formal risk assessments, high-quality training data with documented provenance, human oversight, technical documentation sufficient for third-party audit, and ongoing post-deployment monitoring. Noncompliance can cost up to €15 million or 3% of global revenue, whichever is larger.

Remaining tiers are **limited risk** — transparency duties, like telling users they interact with AI — and **minimal risk** — mostly unregulated, where most research and open-source tools sit.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="EU AI Act risk pyramid. Top: unacceptable risk, banned, such as social scoring. Next: high risk, such as hiring, credit and medical, with risk assessment, human oversight and audit documents. Next: limited risk, with transparency duties. Base: minimal risk, mostly unregulated."><title>EU AI Act risk pyramid. Top: unacceptable risk, banned, such as social scoring. Next: high risk, such as hiring, credit and medical, with risk assessment, human oversight and audit documents. Next: limited risk, with transparency duties. Base: minimal risk, mostly unregulated.</title><desc>Rules get stricter toward the top; most production ML that decides about people lands in the high-risk tier.</desc>
<text class="h" x="16" y="22">EU AI Act: four risk tiers</text>
<polygon class="bxw" points="140,36 176,86 104,86"/>
<polygon class="bxa" points="104,86 176,86 212,136 68,136"/>
<polygon class="bx" points="68,136 212,136 248,186 32,186"/>
<polygon class="bxo" points="32,186 248,186 270,216 10,216"/>
<text class="s" x="140" y="80" text-anchor="middle">ban</text>
<text class="s" x="140" y="118" text-anchor="middle">high</text>
<text class="s" x="140" y="168" text-anchor="middle">limited</text>
<text class="s" x="140" y="208" text-anchor="middle">minimal</text>
<text class="s wa" x="260" y="58">unacceptable: banned</text>
<text class="s m" x="260" y="76">social scoring</text>
<text class="s ac" x="260" y="106">high: hiring, credit, medical</text>
<text class="s m" x="260" y="124">risk checks, human oversight</text>
<text class="s" x="280" y="166">limited: say it is AI</text>
<text class="s ok" x="280" y="206">minimal: mostly free</text>
<text class="s m" x="16" y="250">A fraud model deciding access to finance is likely high risk.</text>
</svg>
<figcaption>Rules get stricter toward the top; most production ML that decides about people lands in the high-risk tier.</figcaption>
</figure>

Across Atlantic, **FDA** has been building regulatory framework for ML in healthcare through **Software as a Medical Device** (SaMD). If ML model diagnoses, monitors, or treats medical condition, it is medical device and needs FDA clearance. Classification uses standard Class I / II / III structure, with most ML-based SaMDs in Class II. Hard part is self-updating models. Traditional devices do not change after approval. ML models retrain on new data. FDA response is **Algorithm Change Protocols**: pre-approved plans describing how model will update, what performance thresholds must hold, and how changes will be validated. Model can evolve, but only inside protocol bounds.

Both frameworks share one thread: they do not regulate technology itself. They regulate *impact* on people. Model can use any architecture it wants. But if it makes decisions about health, freedom, employment, or financial access, you must show it works responsibly, transparently, and with accountability.

Regulatory landscape is still genuinely uncertain. EU AI Act passed, but many provisions will not be enforced until 2025-2027, and interpretive guidance is still being written. FDA approach to continuously learning models is evolving in real time. If you build production ML in regulated domain, part of job is tracking regulations themselves, because target keeps moving.

## ML Team Anti-Patterns

Every production ML failure I have seen was people problem wearing technology costume. Model did not fail because gradient descent broke. It failed because team was organized in way that made failure inevitable.

Most common anti-pattern: **"all researchers, no plumbers."** Team is all data scientists and ML researchers with PhDs. They build beautiful notebook models. Nobody can deploy them. Nobody wants to deploy them, because deployment is "engineering work" and beneath team self-image. Models rot in notebooks while company waits. In fraud system, this looks like state-of-the-art AUC on benchmark dataset and no path to production without three-month engineering rescue from another team.

Inverse is just as destructive: **"all plumbers, no researchers."** Team of software engineers can build excellent infrastructure but lacks statistical grounding to know when model is subtly broken. They ship model with 95% test accuracy without noticing test set shifted away from production, or that wrong 5% is concentrated in one demographic group.

Then comes **premature specialization**. Startup with 8 people hires dedicated computer vision specialist, dedicated NLP specialist, and dedicated recommendation systems specialist before company even knows which ML problem matters most. Six months later, product pivots, and two of three specialists work outside hiring target. Early-stage teams need generalists who can handle whatever ML problem appears. Specialization comes later, after problem space stabilizes.

**No MLOps representation** is silent killer. Team of 10 has 8 data scientists, 1 engineering manager, and 1 backend engineer. Nobody owns deployment pipeline, monitoring infrastructure, data validation, or model versioning. Work gets done ad hoc by whoever has spare capacity, which means it gets done badly or not at all. By time team realizes it needs dedicated MLOps expertise, technical debt is already large.

Final anti-pattern is **organizational isolation**. ML team sits in own corner, away from product, engineering, design, and domain experts. They build what they think is needed, not what is needed. In fraud system, ML team optimizes for AUC while fraud analysts care about precision at top of ranked list. Team measures success differently from people using model, and nobody notices because they do not talk often enough.

Fix for all of this is unsexy: cross-functional teams, clear ownership, healthy balance of research and engineering talent, and enough proximity to end users that team cannot accidentally build wrong thing. I have never seen this done perfectly. I have seen it done well enough.

## Build vs. Buy

At some point, every ML team hits this question: build own ML infrastructure, or buy existing platform? Answer is always "it depends." And dependency is almost never what people first think.

Instinct — especially on strong engineering teams — is to build. Custom solutions feel flexible. Tailored to exact needs. Owning whole stack feels good. But custom infrastructure carries maintenance tax that compounds over time. Every component you build becomes component you must maintain, debug, upgrade, and staff. In-house feature store looks great until engineer who designed it leaves and nobody else understands custom serialization format.

Vendor route — AWS SageMaker, Google Vertex AI, Databricks, MLflow as managed service — trades flexibility for speed and lower maintenance burden. You get working system in weeks instead of months. But you also inherit someone else's opinions about how ML should work, baked into platform abstractions. When use case does not fit those abstractions, you fight platform instead of using it.

For fraud system, decision matrix looks like this. Data pipeline is mostly standard ETL plus some real-time streaming — buying this, like Kafka managed service or cloud data warehouse, is usually right. Feature engineering is domain-specific and tightly tied to fraud patterns team learned — building custom feature computation logic is usually right. Model training is mostly standard supervised learning — managed training service is reasonable. Model serving with low-latency requirements and custom fallback logic often requires building, because vendor serving solutions rarely support exact failure modes you need to handle.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A scale from boring to our edge. Data pipeline and model training sit on the boring side: buy. Feature engineering and low-latency serving with custom fallbacks sit on the edge side: build."><title>A scale from boring to our edge. Data pipeline and model training sit on the boring side: buy. Feature engineering and low-latency serving with custom fallbacks sit on the edge side: build.</title><desc>Buy the parts any company needs; build the parts that carry your domain knowledge or failure handling.</desc>
<defs><marker id="b1509g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Fraud system: buy or build?</text>
<path class="ln" d="M30,120 H448" marker-end="url(#b1509g)" marker-start="url(#b1509g)"/>
<text class="s m" x="30" y="142">boring, standard</text>
<text class="s m" x="450" y="142" text-anchor="end">our edge, domain logic</text>
<rect class="bxo" x="30" y="42" width="120" height="44" rx="6"/><text class="s" x="90" y="61" text-anchor="middle">data pipeline</text><text class="s m" x="90" y="78" text-anchor="middle">managed ETL</text>
<rect class="bxo" x="160" y="42" width="120" height="44" rx="6"/><text class="s" x="220" y="61" text-anchor="middle">training</text><text class="s m" x="220" y="78" text-anchor="middle">managed jobs</text>
<rect class="bxa" x="196" y="160" width="124" height="44" rx="6"/><text class="s" x="258" y="179" text-anchor="middle">features</text><text class="s m" x="258" y="196" text-anchor="middle">fraud patterns</text>
<rect class="bxa" x="330" y="160" width="134" height="44" rx="6"/><text class="s" x="397" y="179" text-anchor="middle">serving</text><text class="s m" x="397" y="196" text-anchor="middle">custom fallbacks</text>
<text class="s ok" x="90" y="108" text-anchor="middle">buy</text>
<text class="s ac" x="397" y="228" text-anchor="middle">build</text>
<text class="s m" x="16" y="244">Revisit as you grow.</text>
</svg>
<figcaption>Buy the parts any company needs; build the parts that carry your domain knowledge or failure handling.</figcaption>
</figure>

Practical answer for most teams is **hybrid**: buy undifferentiated heavy lifting — compute, storage, orchestration, experiment tracking — and build components tied to competitive advantage or domain-specific customization. Biggest mistake is not choosing build or buy. Biggest mistake is failing to revisit choice as team and product evolve. Custom feature store that made sense with 3 features and 1 model becomes liability with 200 features and 15 models. Vendor platform that felt constraining at 2 engineers becomes essential at 20.

Heuristic I keep coming back to: if component would be boring to build — no proprietary logic, no domain-specific innovation, no competitive advantage — buy it. Save engineering hours for parts that make system uniquely good at job.

## Recall
1. Name three kinds of ML technical debt from the 2015 Google paper.
2. What is a data cascade?
3. What are the four risk tiers of the EU AI Act?
4. What is the structured loop of chaos engineering?

<details><summary>Answers</summary>

1. Glue code, pipeline jungles, and configuration debt.
2. Compounding events where a data quality issue in one stage spreads and grows through later stages, so the problem is hard to trace back to its origin.
3. Unacceptable risk (banned), high risk (strict requirements), limited risk (transparency duties), and minimal risk (mostly unregulated).
4. Define steady state, hypothesize the effect of a failure, inject the failure, measure, and compare reality with the hypothesis.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [12 MLOps · Full syllabus](../syllabus/12-mlops.html)
