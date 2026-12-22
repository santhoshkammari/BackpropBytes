# 460 — Platform, teams, governance

**Part:** 12 MLOps
**Section:** Testing, CI/CD & the ML Platform
**Status:** done
**Method:** syllabus → canonical sources → notes → cross-check

## What we are looking at

An ML platform is the shared, self-service product that lets ML teams go from data to a reliable production model without re-inventing infrastructure each time. Team structure decides who builds what and who is on call. Governance decides what is allowed to ship, what evidence must exist, and who can prove it later. The three are one system: a platform nobody adopts is an org problem, and a model nobody can audit is a platform gap.

The syllabus splits the topic three ways:

1. Platform engineering for ML: fundamentals, design, platform as product, serving and monitoring, challenges, build vs buy.
2. Team structures: who builds what, and the anti-patterns.
3. Model governance and compliance: the regulatory landscape.

---

## 1. Platform engineering for ML

### 1.1 ML platform fundamentals

**Definition.** Evan Bottcher's definition, quoted in Martin Fowler's "[Talk about platforms](https://martinfowler.com/articles/talk-about-platforms.html)":

> A digital platform is a foundation of self-service APIs, tools, services, knowledge and support which are arranged as a compelling internal product. Autonomous delivery teams can make use of the platform to deliver product features at a higher pace, with reduced coordination.

Three words carry the weight: **self-service** (no ticket queue), **internal product** (a customer exists), and **reduced coordination** (the point is fewer hand-offs, not more tooling).

**What an ML platform provides.** The exact list depends on the company, but the recurring capabilities are:

- **Compute and storage**: GPUs and CPUs on demand, quotas, isolation, a shared artifact store.
- **Data and features**: ingestion, a feature store, lineage, dataset versioning, point-in-time correctness.
- **Experimentation**: tracking of runs, parameters, metrics and artifacts; a model registry.
- **Pipelines**: orchestration, CI/CD for pipeline components, scheduled and event-driven retraining.
- **Serving**: batch, online, streaming and edge inference; a gateway, autoscaling, canary and rollback.
- **Monitoring**: system metrics, data quality, drift, model quality, business KPIs, alerts.
- **Interface and knowledge**: a portal or CLI, templates, docs, examples, support.
- **Governance**: access control, approvals, audit logs, model documentation, retention.

This is the same picture Google Cloud's "[MLOps: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)" draws from the Hidden Technical Debt paper: the ML code is a small part of the system, surrounded by configuration, data collection, verification, feature engineering, testing, resource management, serving and monitoring.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="ML platform capability map: six layers (interface, experiment, data, pipeline, serving, infrastructure) with governance and observability as rails that cut across all of them.">
<defs><marker id="r460a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">ML platform capability map</text>
<rect class="bxa" x="16" y="34" width="316" height="38" rx="5"/>
<text x="174" y="50" text-anchor="middle">Interface</text>
<text class="s m" x="174" y="65" text-anchor="middle">portal · SDK/CLI · templates · docs</text>
<rect class="bx" x="16" y="82" width="316" height="38" rx="5"/>
<text x="174" y="98" text-anchor="middle">Experiment</text>
<text class="s m" x="174" y="113" text-anchor="middle">tracking · registry · evaluation</text>
<rect class="bx" x="16" y="130" width="316" height="38" rx="5"/>
<text x="174" y="146" text-anchor="middle">Data</text>
<text class="s m" x="174" y="161" text-anchor="middle">ingestion · features · lineage</text>
<rect class="bx" x="16" y="178" width="316" height="38" rx="5"/>
<text x="174" y="194" text-anchor="middle">Pipeline</text>
<text class="s m" x="174" y="209" text-anchor="middle">orchestration · CI/CD · triggers</text>
<rect class="bx" x="16" y="226" width="316" height="38" rx="5"/>
<text x="174" y="242" text-anchor="middle">Serving</text>
<text class="s m" x="174" y="257" text-anchor="middle">batch · online · gateway · cache</text>
<rect class="bx" x="16" y="274" width="316" height="38" rx="5"/>
<text x="174" y="290" text-anchor="middle">Infrastructure</text>
<text class="s m" x="174" y="305" text-anchor="middle">compute · storage · network · GPUs</text>
<rect class="bxw" x="344" y="34" width="120" height="136" rx="5"/>
<text class="h" x="404" y="54" text-anchor="middle">Governance</text>
<text class="s" x="404" y="76" text-anchor="middle">inventory</text>
<text class="s" x="404" y="94" text-anchor="middle">access</text>
<text class="s" x="404" y="112" text-anchor="middle">approvals</text>
<text class="s" x="404" y="130" text-anchor="middle">audit</text>
<text class="s" x="404" y="148" text-anchor="middle">model cards</text>
<rect class="bxo" x="344" y="178" width="120" height="134" rx="5"/>
<text class="h" x="404" y="198" text-anchor="middle">Observability</text>
<text class="s" x="404" y="220" text-anchor="middle">metrics</text>
<text class="s" x="404" y="238" text-anchor="middle">logs</text>
<text class="s" x="404" y="256" text-anchor="middle">traces</text>
<text class="s" x="404" y="274" text-anchor="middle">drift</text>
<text class="s" x="404" y="292" text-anchor="middle">alerts</text>
<text class="s m" x="16" y="340">Governance and observability cut across every layer; neither is a layer of its own.</text>
</svg>
<figcaption>The platform is a stack of self-service capabilities, with governance and observability cutting across all of them.</figcaption>
</figure>

**Platform vs MLOps.** MLOps is the practice and culture (automate, test, monitor, retrain). The platform is the product that makes the practice cheap. Google's maturity levels describe automation, not tool count:

- **Level 0, manual**: notebook-driven, a data scientist hands a model to an engineering team, no CI/CD, no active monitoring.
- **Level 1, pipeline automation**: the training pipeline is automated and retrains continuously; a human still changes the pipeline code.
- **Level 2, CI/CD automation**: the pipeline itself is built, tested and deployed automatically; drift or a merge can retrain and deploy without a human.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three MLOps maturity levels: level 0 manual notebook to deployment, level 1 automated training pipeline with continuous training, level 2 automated CI/CD plus continuous training.">
<defs><marker id="r460m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="30" width="130" height="70" rx="6"/>
<text class="h" x="85" y="52" text-anchor="middle">Level 0</text>
<text class="s" x="85" y="72" text-anchor="middle">manual, notebook</text>
<text class="s" x="85" y="88" text-anchor="middle">handoff, no CI/CD</text>
<path class="ln" d="M150,65 H175" marker-end="url(#r460m)"/>
<rect class="bxa" x="175" y="30" width="130" height="70" rx="6"/>
<text class="h" x="240" y="52" text-anchor="middle">Level 1</text>
<text class="s" x="240" y="72" text-anchor="middle">automated training</text>
<text class="s" x="240" y="88" text-anchor="middle">pipeline, CT</text>
<path class="ln" d="M305,65 H330" marker-end="url(#r460m)"/>
<rect class="bxo" x="330" y="30" width="130" height="70" rx="6"/>
<text class="h" x="395" y="52" text-anchor="middle">Level 2</text>
<text class="s" x="395" y="72" text-anchor="middle">automated CI/CD</text>
<text class="s" x="395" y="88" text-anchor="middle">+ continuous training</text>
<path class="ln dash" d="M395,100 V140 H85 V100" marker-end="url(#r460m)"/>
<text class="s m" x="240" y="158" text-anchor="middle">the loop closes: drift or a merge triggers retraining</text>
<text class="s m" x="20" y="190">Level 1 automates the model. Level 2 automates the pipeline that makes the model.</text>
<text class="s m" x="20" y="210">Most teams are at level 0 or 1; level 2 needs real tests and monitoring first.</text>
</svg>
<figcaption>MLOps maturity is about how much of the train-deploy-monitor loop runs without a human, not how many tools you own.</figcaption>
</figure>

**Platform and developer experience.** Platform engineering as a discipline is broader than ML: it is "the method and discipline of designing and building platforms that enable self-service capabilities" ([platformengineering.org](https://platformengineering.org/blog/what-is-platform-engineering)). In software, the result is an **Internal Developer Platform (IDP)**: "a set of paved paths that give developers self-service access to everything they need". [internaldeveloperplatform.org](https://internaldeveloperplatform.org/what-is-an-internal-developer-platform/) lists five core components: application configuration management, infrastructure orchestration, environment management, deployment management, and role-based access control. ML platforms add the ML-specific layers (features, experiments, model registry, model serving, drift monitoring) on top of the same foundation.

**The maturity model.** The CNCF Platform Engineering maturity model ([tag-app-delivery.cncf.io](https://tag-app-delivery.cncf.io/whitepapers/platform-eng-maturity-model/)) scores five aspects on four levels: **Investment** (funding and people), **Adoption** (who uses it), **Interfaces** (how usable it is), **Operations** (how well it runs), and **Measurement** (how you know it works). It is a useful checklist because it treats adoption and measurement as first-class, not afterthoughts.

### 1.2 Platform design

Design starts from user journeys, not from tools. The core journeys for an ML platform are:

1. **Notebook to production**: train a model, register it, deploy it, get a URL.
2. **Retrain**: a scheduled or drift-triggered pipeline produces a better candidate and promotes it safely.
3. **Debug**: given a bad prediction, find the model version, the data version, the features and the logs.
4. **Roll back**: undo a bad deploy in minutes, not days.
5. **Audit**: prove who approved what, on which data, with which evaluation.
6. **Self-serve**: add a feature, a model, a service or a team without filing a ticket.

**Design principles that survive contact with users:**

- **Thin MVP, paved path first.** Pick the most common journey, make it excellent end to end, and expand. A platform with ten half-finished tools is worse than one with three complete ones.
- **Opinionated defaults with escape hatches.** Most users want one obvious way; experts need a way out. If there is no escape hatch, experts build shadow infrastructure.
- **API-first, UI-second.** The portal is a view over APIs; automation, CI and agents all need the same operations.
- **Integrate, don't rebuild.** Use commodity pieces: object storage, Kubernetes, MLflow for tracking, KServe or Triton for serving, Feast for features. Spend your engineers on the glue that is unique to your company.
- **Self-service with guardrails.** Gold-standard templates, policy as code, quotas, and RBAC. Approval by exception, not by default.
- **Reproducibility by construction.** Every artifact points to code commit, data snapshot, environment image, parameters and metrics. If provenance is optional, it will be missing when you need it.
- **Multi-tenant from day one.** Namespaces, quotas, cost showback, secrets isolation. Retrofitting tenancy is painful.
- **Design for failure.** Idempotent pipelines, retries, dead-letter queues, health checks, canaries, rollback. A platform that can't roll back is a liability.
- **Measure the path, not the tool.** Time to first model, time from commit to prod, percentage of models with monitoring, cost per training hour.

**Kubernetes-native vs managed.** [Kubeflow](https://www.kubeflow.org/docs/started/introduction/) is the canonical open-source, Kubernetes-native ML platform: modular components for notebooks, pipelines, Katib (hyperparameter search), the training operator, KServe (serving) and the model registry, now a CNCF graduated project. The trade-off is control versus operating burden. A managed stack (SageMaker, Vertex AI, Databricks, Azure ML) gives you a working platform on day one, at the cost of money, some lock-in and less control over the details. Most real platforms are hybrids: managed storage and compute, open-source serving and tracking, in-house glue.

**The portal.** [Backstage](https://backstage.io/docs/overview/what-is-backstage) (open source, originally Spotify, a CNCF project) is the reference developer portal: a software catalog (who owns what), software templates (scaffold a new service or model), and TechDocs (docs next to code). For ML, a portal is where a scientist finds the model, its owner, its card, its dashboards and its deploy button. A portal is not the platform: it is the interface to it. Teams that buy a portal before they have a platform end up with a beautiful index of nothing.

**Two axes of design.** Chip Huyen's "[Why data scientists shouldn't need to know Kubernetes](https://huyenchip.com/2021/09/13/data-science-infrastructure.html)" separates two problems that are often conflated:

- **Infrastructure abstraction**: hide the cluster (Kubeflow, Metaflow). The user writes Python; the platform schedules containers.
- **Workflow orchestration**: describe the DAG (Airflow, Prefect, Argo). The user thinks in steps, dependencies and schedules.

A good platform gives both: an abstraction for the common case, an orchestrator for the complicated one. If you only give one, users bolt on the other themselves.

### 1.3 Platform as product

Treat the platform as a product with **users, a product owner, a roadmap, a support channel and a lifecycle**. Martin Fowler's "[Platform prerequisites](https://martinfowler.com/articles/platform-prerequisites.html)" argues that most platform failures are not technical: there is no business case, no clear user, no product management, and no plan for a multi-year life. Thoughtworks' "[Infrastructure as Product](https://www.thoughtworks.com/insights/articles/infrastructure-as-product)" makes the same point from the platform team's side: without a product owner and customer focus, the platform becomes a cost center that nobody uses.

**What "product" changes in practice:**

- **Discovery**: interview ML teams, watch them work, find the real friction (often data access, not GPUs).
- **Roadmap**: a short list of journeys, not a list of tools.
- **Marketing and docs**: if nobody knows the path exists, it doesn't.
- **Support and SLAs**: office hours, a chat channel, an incident process, a deprecation policy.
- **Metrics**: adoption, time to first model, lead time to prod, self-service ratio, user satisfaction, uptime, cost.
- **Backlog**: driven by user pain and measured gaps, not by the latest conference tool.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The platform product loop: ML teams use the platform, a thin MVP paved path is built, adoption and lead time are measured, then the platform is iterated or deprecated, with a product owner at the centre.">
<defs><marker id="r460p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Platform as product: the loop</text>
<rect class="bxo" x="40" y="50" width="160" height="50" rx="6"/>
<text x="120" y="72" text-anchor="middle">ML teams</text>
<text class="s m" x="120" y="88" text-anchor="middle">real friction, real jobs</text>
<rect class="bxa" x="280" y="50" width="160" height="50" rx="6"/>
<text x="360" y="72" text-anchor="middle">Thin MVP</text>
<text class="s m" x="360" y="88" text-anchor="middle">one journey, end to end</text>
<rect class="bxo" x="280" y="200" width="160" height="50" rx="6"/>
<text x="360" y="222" text-anchor="middle">Measure</text>
<text class="s m" x="360" y="238" text-anchor="middle">adoption · lead time · cost</text>
<rect class="bxa" x="40" y="200" width="160" height="50" rx="6"/>
<text x="120" y="222" text-anchor="middle">Iterate or retire</text>
<text class="s m" x="120" y="238" text-anchor="middle">backlog, docs, deprecation</text>
<path class="ln" d="M200,75 H280" marker-end="url(#r460p)"/>
<path class="ln" d="M360,100 V200" marker-end="url(#r460p)"/>
<path class="ln" d="M280,225 H200" marker-end="url(#r460p)"/>
<path class="ln" d="M120,200 V100" marker-end="url(#r460p)"/>
<rect class="bx dash" x="170" y="130" width="140" height="40" rx="6"/>
<text class="s" x="240" y="148" text-anchor="middle">product owner</text>
<text class="s m" x="240" y="163" text-anchor="middle">+ support + backlog</text>
<text class="s m" x="20" y="284">A platform with no users is not a platform; it is a side project with a budget.</text>
</svg>
<figcaption>The platform improves only when adoption and outcomes are measured and fed back into a product backlog.</figcaption>
</figure>

**The failure mode with numbers.** Thoughtworks reports a fintech where the platform, 18 months in, served only about **2% of workloads**. The tooling existed; the product didn't. The lesson: adoption is the metric, not feature count.

**Lifetime.** Fowler's article frames platforms as long-lived products with a three-to-five-year horizon between major generations. Plan for migration, versioning and deprecation from the start. A platform is a commitment, not a project.

### 1.4 Serving and monitoring

**Serving modes.**

- **Batch**: score a table nightly; simplest, cheapest, easy to test.
- **Online (real-time)**: a request-response API with a latency budget; needs a feature store, a model server, autoscaling and a gateway.
- **Streaming**: consume events, emit predictions continuously; hardest to test.
- **Edge / embedded**: ship the model to a phone or device; versioning and telemetry are the hard parts.

**The serving stack.** A request typically goes: client → gateway (auth, rate limit, routing, canary) → model server (Triton, KServe, TorchServe, vLLM for LLMs) → feature lookup (online store) → post-processing / guardrails → response. Around it: a model registry for versions, a cache, a queue for async work, and a fallback path when the model is down.

Numbers from a famous platform: Uber's [Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/) describes a six-step workflow (manage data, train, evaluate, deploy, predict, monitor), a feature store with on the order of 10,000 features, a model repository, multiple deployment targets (online, offline, library), and monitoring of predictions and feature quality. Uber reports serving at hundreds of thousands of predictions per second with low-millisecond p95 latency. The exact numbers matter less than the shape: a shared feature path, a registry, a uniform serving layer, and monitoring as part of the product.

**Monitoring is layered.** Each layer answers a different question:

1. **System**: is it up, fast and saturated? Latency p50/p95/p99, error rate, QPS, GPU/CPU/memory.
2. **Data quality**: is the input what we expected? Schema, nulls, ranges, cardinality, freshness.
3. **Drift**: has the distribution moved? Covariate shift in features, label shift, concept drift in the input-target relation.
4. **Model quality**: is it still accurate? Needs labels, which arrive late or never.
5. **Business**: is it helping? Conversion, revenue, fraud loss, customer complaints.
6. **Trust / LLM-specific**: hallucinations, toxicity, prompt injection, cost per request, retrieval quality, eval scores.

Chip Huyen's "[Data distribution shifts and monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)" makes the central point: ML systems fail **silently**. A web service throws a 500; a model keeps returning confident garbage. That is why you monitor features and predictions, not just errors, and why you need a labeled holdout or delayed labels to measure accuracy at all.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A request path from client through gateway to model server and response, with the feature store feeding the model server, and five monitoring signal groups (system, data, drift, model, business) triggering an alert to retrain or roll back.">
<defs><marker id="r460s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">Serving path and what to watch</text>
<rect class="bx" x="16" y="38" width="72" height="38" rx="5"/>
<text class="s" x="52" y="61" text-anchor="middle">client</text>
<rect class="bxa" x="108" y="38" width="84" height="38" rx="5"/>
<text class="s" x="150" y="61" text-anchor="middle">gateway</text>
<rect class="bxa" x="212" y="38" width="104" height="38" rx="5"/>
<text class="s" x="264" y="61" text-anchor="middle">model server</text>
<rect class="bx" x="336" y="38" width="84" height="38" rx="5"/>
<text class="s" x="378" y="61" text-anchor="middle">response</text>
<path class="ln" d="M88,57 H108" marker-end="url(#r460s)"/>
<path class="ln" d="M192,57 H212" marker-end="url(#r460s)"/>
<path class="ln" d="M316,57 H336" marker-end="url(#r460s)"/>
<rect class="bxo" x="212" y="100" width="104" height="34" rx="5"/>
<text class="s" x="264" y="122" text-anchor="middle">feature store</text>
<path class="ln" d="M264,100 V76" marker-end="url(#r460s)"/>
<text class="h" x="16" y="172">Monitoring layers</text>
<rect class="bx" x="16" y="184" width="86" height="44" rx="5"/>
<text class="s" x="59" y="202" text-anchor="middle">system</text>
<text class="s m" x="59" y="218" text-anchor="middle">latency</text>
<rect class="bx" x="110" y="184" width="86" height="44" rx="5"/>
<text class="s" x="153" y="202" text-anchor="middle">data</text>
<text class="s m" x="153" y="218" text-anchor="middle">schema</text>
<rect class="bx" x="204" y="184" width="86" height="44" rx="5"/>
<text class="s" x="247" y="202" text-anchor="middle">drift</text>
<text class="s m" x="247" y="218" text-anchor="middle">P(X)</text>
<rect class="bx" x="298" y="184" width="86" height="44" rx="5"/>
<text class="s" x="341" y="202" text-anchor="middle">model</text>
<text class="s m" x="341" y="218" text-anchor="middle">AUC</text>
<rect class="bx" x="392" y="184" width="72" height="44" rx="5"/>
<text class="s" x="428" y="202" text-anchor="middle">business</text>
<text class="s m" x="428" y="218" text-anchor="middle">KPI</text>
<path class="ln" d="M240,228 V258" marker-end="url(#r460s)"/>
<rect class="bxw" x="120" y="260" width="240" height="36" rx="5"/>
<text class="s" x="240" y="283" text-anchor="middle">alert → retrain, canary, or roll back</text>
<text class="s m" x="16" y="312">Labels arrive late: watch features and predictions first, accuracy when labels land.</text>
</svg>
<figcaption>Every serving path needs a parallel monitoring path, and monitoring needs an action: retrain, canary or roll back.</figcaption>
</figure>

**Drift, precisely.** [Huyen's article](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html) separates:

- **Covariate shift**: `P(X)` changes, `P(Y|X)` stays. Example: a new user segment with different device mix.
- **Label shift**: `P(Y)` changes, `P(X|Y)` stays. Example: fraud rate jumps after a policy change.
- **Concept drift**: `P(Y|X)` changes. Example: what "spam" looks like evolves.

The response differs: covariate shift may just need retraining on fresh data; concept drift may need new features or a new label definition. Monitoring a single "drift score" without knowing which one you have leads to the wrong fix.

**Training-serving skew.** Google's [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) and the MLOps guide both stress it: the features used in training must be computed the same way at serving. The classic fixes are a shared feature store ([Feast](https://docs.feast.dev/) provides an offline store for training, an online store for serving, and point-in-time correctness), shared transformation code, and logging serving features back to compare with training.

**Feedback loops.** Sculley et al.'s "[Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf)" (NeurIPS 2015) names direct and hidden feedback loops: a model influences the data it will train on next. A recommender that only shows what it likes stops learning about the rest. Mitigations: randomization, holdout traffic, exploration, and isolating parts of the data from model influence.

**For LLM serving**, the stack grows a gateway and router, cache (exact and semantic), guardrails (input and output), tracing, evals and cost controls. Chip Huyen's "[Building a generative AI platform](https://huyenchip.com/2024/07/25/genai-platform.html)" lays these out; the platform job is to make them uniform across teams instead of each team rebuilding a proxy.

### 1.5 Platform challenges

- **Cost and capacity.** GPUs are expensive and scarce; idle notebooks waste them. You need quotas, preemption, fair scheduling, showback and a kill policy. Cost per useful training hour is a platform metric.
- **Security and compliance.** Secrets, PII, dataset access, model artifacts (weights can leak data), supply chain (a malicious model file), multi-tenant isolation. A platform centralizes risk, which is good only if it also centralizes controls.
- **Complexity and tool sprawl.** Every year brings a new orchestrator, feature store and vector database. Integration and upgrades consume the team. Buy or reuse more than you think.
- **Adoption and trust.** Shadow ML is the signal: teams bypass the platform because it is slow, unclear or unreliable. Fix the path, don't mandate it.
- **Measurement.** Platform value is diffuse. Without adoption, lead time and cost metrics, the budget conversation is political.
- **Talent and on-call.** Platform engineers need distributed systems skills, ML empathy and product skills. Burnout is real if the same team builds and supports everything.
- **Vendor lock-in and exit.** Managed services are convenient until the price changes or the feature disappears. Keep the data and artifact formats portable.
- **Model sprawl.** Hundreds of models with no inventory, no owner, no card. Governance and the registry are the answer.
- **The platform is never done.** Data and workloads change; a platform frozen at launch decays.

### 1.6 Build vs buy

The real options:

1. **Buy an end-to-end managed platform**: SageMaker, Vertex AI, Azure ML, Databricks. Fast start, high monthly cost, less control, some lock-in.
2. **Assemble open source**: Kubeflow (or Ray) + MLflow + Feast + KServe + Argo + Prometheus/Grafana. More control and no license, but you own integration, upgrades and on-call.
3. **Build in house**: maximum fit, maximum cost, slowest. Justified only when the platform itself is the differentiator or the constraints are unusual (regulated data, special hardware, extreme latency).
4. **Hybrid (the common answer)**: managed commodity layers (storage, compute, tracking, serving runtime) plus a thin in-house layer that encodes your domain: feature definitions, evaluation gates, promotion policy, portal, governance workflow.

**A decision framework.** Score each capability on:

- **Strategic differentiation**: does this make the product better in a way competitors can't copy? Build only here.
- **Market maturity**: is there a mature product that covers 80%? Buy it.
- **Integration cost**: how much glue is needed? Sometimes "buy" means a year of integration anyway.
- **Total cost of ownership**: license + infra + people + migration + exit. Building is never just the first version; it is the on-call, upgrades, docs and support.
- **Compliance and data residency**: can the vendor meet your constraints?
- **Scale and latency**: will the vendor's price or performance break at your scale?
- **Exit cost**: can you move data and artifacts out?

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Build versus buy decision flow: if a capability is not a differentiator, buy managed or open source; if it is, check whether a mature product covers most of it, then buy and extend or build small while owning the interface.">
<defs><marker id="r460b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="16" width="220" height="36" rx="6"/>
<text x="240" y="39" text-anchor="middle">New platform capability</text>
<path class="ln" d="M240,52 V66 H125 V80" marker-end="url(#r460b)"/>
<rect class="bx" x="20" y="82" width="210" height="50" rx="6"/>
<text x="125" y="103" text-anchor="middle">Core to how we win?</text>
<text class="s m" x="125" y="120" text-anchor="middle">data, eval, workflow, latency</text>
<path class="ln" d="M230,107 H250" marker-end="url(#r460b)"/>
<text class="s m" x="240" y="99" text-anchor="middle">no</text>
<rect class="bxo" x="250" y="82" width="210" height="50" rx="6"/>
<text x="355" y="103" text-anchor="middle">Buy managed or OSS</text>
<text class="s m" x="355" y="120" text-anchor="middle">storage, orchestration, tracking</text>
<path class="ln" d="M125,132 V170" marker-end="url(#r460b)"/>
<text class="s m" x="134" y="154">yes</text>
<rect class="bx" x="20" y="172" width="210" height="50" rx="6"/>
<text x="125" y="193" text-anchor="middle">Mature product covers 80%?</text>
<text class="s m" x="125" y="210" text-anchor="middle">serving runtime, registry, store</text>
<path class="ln" d="M230,197 H250" marker-end="url(#r460b)"/>
<text class="s m" x="240" y="189" text-anchor="middle">yes</text>
<rect class="bxo" x="250" y="172" width="210" height="50" rx="6"/>
<text x="355" y="193" text-anchor="middle">Buy, then extend</text>
<text class="s m" x="355" y="210" text-anchor="middle">thin layer: gates, portal, policy</text>
<path class="ln" d="M125,222 V260" marker-end="url(#r460b)"/>
<text class="s m" x="134" y="244">no</text>
<rect class="bxa" x="20" y="262" width="210" height="50" rx="6"/>
<text x="125" y="283" text-anchor="middle">Build small</text>
<text class="s m" x="125" y="300" text-anchor="middle">own the interface, not the world</text>
<rect class="bx dash" x="250" y="262" width="210" height="50" rx="6"/>
<text class="s" x="355" y="283" text-anchor="middle">Every branch still owns:</text>
<text class="s m" x="355" y="300" text-anchor="middle">data contract · eval · governance</text>
</svg>
<figcaption>Differentiation decides where you build; everything else is a buy-or-reuse decision with a TCO calculation.</figcaption>
</figure>

**Rules of thumb.**

- Buy commodity, build the differentiator. The differentiator is rarely the orchestrator; it is usually the data, the features, the evaluation and the workflow.
- Prefer open standards and portable formats (ONNX, Parquet, MLflow model format, S3-compatible storage) to reduce exit cost.
- Count people, not just licenses. A five-person platform team costs more than many vendor contracts.
- Start managed, replace the expensive or limiting layer when you have evidence. The reverse (build first, migrate later) is much more expensive.
- Revisit every two years: vendor prices, capabilities and your scale change.

---

## 2. Team structures — who builds what

### 2.1 The roles

- **Data scientist**: defines the problem, explores data, builds and evaluates models, owns the metric.
- **ML engineer**: turns the model into a service and a pipeline; owns training, serving, performance.
- **Data engineer**: ingestion, warehouse, features, lineage, quality.
- **Platform engineer**: the shared platform, self-service, developer experience.
- **SRE / DevOps**: reliability, on-call, infrastructure, security baseline.
- **Product manager**: the business outcome, priorities, adoption.
- **Domain expert / risk / compliance**: what the model means in the world, what the regulator expects.
- **Model owner**: accountable for the model's outcomes, including after the builders move on.

The names matter less than the gaps: if nobody owns the model in production, it will rot; if nobody owns the platform, every team will build their own.

### 2.2 The common shapes

- **Centralized ML team**: one team builds models for the whole company. Good for scarce expertise and standards; bad for domain context and a growing queue.
- **Embedded / federated**: data scientists sit in product teams. Good for context and speed; bad for duplicated infrastructure and inconsistent practice.
- **Hub and spoke**: a central platform and standards, with embedded model teams. The usual best fit at medium scale.
- **Platform team + stream-aligned teams**: the Team Topologies shape; the platform provides self-service, the stream-aligned team owns the product and the model.

### 2.3 Team Topologies

[Team Topologies](https://teamtopologies.com/key-concepts) (Skelton and Pais) gives a vocabulary:

- **Four fundamental team types**:
  - **Stream-aligned**: aligned to a flow of business value; owns the product, the model and the outcome.
  - **Platform**: provides a self-service platform as a product to other teams.
  - **Enabling**: helps other teams learn a capability for a short time, then leaves.
  - **Complicated-subsystem**: owns a deeply specialized part (a serving engine, a feature store, a distributed trainer).
- **Three interaction modes**:
  - **Collaboration**: two teams work closely for a period (high bandwidth, high cost).
  - **X-as-a-Service**: one team consumes another's service with minimal interaction.
  - **Facilitating**: one team helps another learn.
- **The team-first approach (TVP)**: organize around the flow of value and the cognitive load on teams, not around the org chart or a technology.
- **Cognitive load**: a team can only hold so much. The platform exists to reduce the load on stream-aligned teams.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Team topology map: a stream-aligned team owning the model and outcome, served by a platform team via X-as-a-Service, taught by an enabling team via facilitating, and collaborating with a complicated-subsystem team.">
<defs><marker id="r460t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">Team Topologies, ML edition</text>
<rect class="bxo" x="20" y="40" width="200" height="64" rx="6"/>
<text x="120" y="64" text-anchor="middle">Stream-aligned</text>
<text class="s m" x="120" y="82" text-anchor="middle">owns the product, model, outcome</text>
<text class="s m" x="120" y="97" text-anchor="middle">and on-call</text>
<rect class="bxa" x="260" y="40" width="200" height="64" rx="6"/>
<text x="360" y="64" text-anchor="middle">Platform</text>
<text class="s m" x="360" y="82" text-anchor="middle">self-service paved path</text>
<text class="s m" x="360" y="97" text-anchor="middle">as a product</text>
<path class="la" d="M260,72 H220" marker-end="url(#r460t)"/>
<text class="s ac" x="240" y="64" text-anchor="middle">X-as-a-Service</text>
<rect class="bx" x="20" y="190" width="200" height="64" rx="6"/>
<text x="120" y="214" text-anchor="middle">Enabling</text>
<text class="s m" x="120" y="232" text-anchor="middle">teaches, pairs, leaves</text>
<text class="s m" x="120" y="247" text-anchor="middle">after the skill sticks</text>
<rect class="bx" x="260" y="190" width="200" height="64" rx="6"/>
<text x="360" y="214" text-anchor="middle">Complicated-subsystem</text>
<text class="s m" x="360" y="232" text-anchor="middle">serving engine, feature store,</text>
<text class="s m" x="360" y="247" text-anchor="middle">distributed trainer</text>
<path class="ln dash" d="M120,190 V104" marker-end="url(#r460t)"/>
<text class="s m" x="128" y="150">facilitating</text>
<path class="ln dash" d="M360,190 V104" marker-end="url(#r460t)"/>
<text class="s m" x="368" y="150">collaboration</text>
<text class="s m" x="16" y="292">Rule: every model has one accountable owner, one platform to build on, and a path to on-call.</text>
</svg>
<figcaption>The platform team serves stream-aligned teams; enabling and specialist teams help without owning the product.</figcaption>
</figure>

### 2.4 ML team anti-patterns

1. **The handoff wall.** A data scientist hands a notebook to an engineering team that has never seen the data. The model arrives late, loses features, and nobody can debug it. Fix: the model team stays involved through production, or the platform makes the handoff executable (pipeline, tests, contract).
2. **The full-stack unicorn.** One person owns data, training, infrastructure, serving and on-call. It works for one model and collapses at five. Fix: platform for the common path, specialization around it.
3. **The research island.** A team optimizes offline metrics with no product owner and no route to production. Fix: a business owner and a deployment target from day one.
4. **The central bottleneck.** One ML team owns every model in the company; the queue is measured in quarters. Fix: hub and spoke, or embedded teams with a platform.
5. **The platform gatekeeper.** The platform team is a ticket queue with approvals. Users route around it. Fix: self-service, golden paths, policy as code.
6. **The AI team without a domain.** A central "AI team" builds models it doesn't understand for teams that don't trust them. Fix: domain ownership of the outcome, ML expertise as support.
7. **Shadow ML.** Teams use their own cloud accounts, notebooks and unregistered models. It looks fast until an audit or an outage. Fix: make the paved path faster than the shadow path.
8. **No one on call.** The model is deployed and abandoned. Fix: an owner, an escalation path, and monitoring tied to an action.
9. **Reorg-driven platform.** The team exists because of an org chart, not because of a user journey. Fix: a product owner, users, and adoption metrics.

---

## 3. Model governance and compliance

### 3.1 What governance is

Governance is the set of **decision rights, controls, evidence and accountability** that surrounds a model's life. It answers:

- **Inventory**: what models exist, where, owned by whom, used by what?
- **Classification**: how risky is each one (impact on people, autonomy, data sensitivity, regulation)?
- **Approval**: who signs off, with what evidence, before production?
- **Documentation**: what is it for, how was it trained and evaluated, what are its limits (model card, datasheet)?
- **Validation**: independent review, testing, fairness and robustness checks, "effective challenge".
- **Change control**: every retrain, prompt change or vendor model swap is a change with a diff and an approval.
- **Monitoring**: ongoing performance, drift, incidents, complaints.
- **Incident response**: detection, kill switch, rollback, notification, post-mortem.
- **Retention and audit**: logs, artifacts, decisions, kept long enough for a regulator or an internal audit.
- **Deprecation**: a model has an end-of-life plan, not just a launch.

### 3.2 The documentation backbone

- **[Model Cards](https://arxiv.org/abs/1810.03993)** (Mitchell et al., 2019): a short document per model with intended use, factors (groups and conditions), metrics, evaluation data, training data, quantitative analyses (disaggregated by group), ethical considerations and caveats. The point is to make performance claims precise: "92% accuracy" means nothing without the population, the slice and the threshold.
- **[Datasheets for Datasets](https://arxiv.org/abs/1803.09010)** (Gebru et al.): the same idea for data: motivation, composition, collection, preprocessing, uses, distribution, maintenance. Data has owners, limits and a lifecycle.
- **Lineage**: dataset → feature → training run → model version → deployment → prediction logs. Without lineage, an incident investigation is archaeology.

### 3.3 Model risk management

In financial services, the reference is the Federal Reserve's **SR 11-7** (2011) on model risk management. Its three pillars: model development, implementation and use; model validation; and governance, policies and controls. "Effective challenge" means someone with the authority and expertise questions the assumptions. Even outside banking, the pattern is sound: the model builder should not be the only reviewer, and the validation should be independent and documented.

For AI, the [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) (AI RMF 1.0, 2023, voluntary) organizes the work into four functions:

- **Govern**: policies, roles, accountability, culture.
- **Map**: context, users, impacts, risks.
- **Measure**: test, evaluate, monitor, track.
- **Manage**: prioritize, respond, recover, communicate.

It also names trustworthy characteristics: valid and reliable, safe, secure and resilient, accountable and transparent, explainable and interpretable, privacy-enhanced, fair.

### 3.4 The regulatory landscape

There is no single AI law. A company faces a stack:

- **EU AI Act** ([high-level summary](https://artificialintelligenceact.eu/high-level-summary/)): the first broad horizontal AI regulation. It is **risk-based**:
  - **Unacceptable risk**: banned practices.
  - **High risk**: annex-listed uses (e.g., hiring, credit, critical infrastructure, some safety components). Heavy obligations: risk management, data governance, technical documentation, logging, transparency, human oversight, accuracy/robustness/cybersecurity, conformity assessment, post-market monitoring.
  - **Limited risk**: transparency duties (disclose chatbots, label synthetic content, deepfakes).
  - **Minimal risk**: no extra obligations.
  - It also regulates **general-purpose AI (GPAI)** models with transparency and, for systemic risk, evaluation and incident reporting. It entered into force in August 2024 and applies in stages through 2027; the exact timeline has been amended, so check the current version.
- **NIST AI RMF** (US, voluntary): the de facto language for AI risk programs, often mapped to ISO.
- **ISO/IEC 42001** (2023): a certifiable AI management system standard (AIMS), in the ISO 27001 family. It asks for an AI policy, roles, risk assessment, lifecycle controls, supplier management, incident handling and continuous improvement. **ISO/IEC 23894** gives AI risk management guidance.
- **OECD AI Principles** ([oecd.ai](https://oecd.ai/en/ai-principles)): adopted 2019, updated 2024. Five values-based principles: inclusive growth and well-being; human rights and democratic values; transparency and explainability; robustness, safety and security; accountability.
- **Sector rules**: financial services (SR 11-7, supervisory guidance, consumer credit rules), healthcare (FDA device rules, HIPAA), employment and housing (anti-discrimination), privacy (GDPR, India's DPDP Act 2023), and procurement rules.
- **Standards and documentation**: model cards, datasheets, ISO 42001, NIST AI RMF profiles.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The risk-tier ladder: unacceptable risk is prohibited; high risk gets full lifecycle controls and conformity assessment; limited risk gets transparency duties; minimal risk follows ordinary product rules.">
<text class="h" x="16" y="22">The regulatory ladder (EU AI Act logic)</text>
<rect class="bxw" x="16" y="40" width="230" height="42" rx="5"/>
<text x="30" y="60">Unacceptable</text>
<text class="s m" x="30" y="75">prohibited</text>
<rect class="bxa" x="16" y="92" width="320" height="42" rx="5"/>
<text x="30" y="112">High risk</text>
<text class="s m" x="30" y="127">full lifecycle controls, human oversight, audit</text>
<rect class="bx" x="16" y="144" width="400" height="42" rx="5"/>
<text x="30" y="164">Limited risk</text>
<text class="s m" x="30" y="179">transparency: say it is AI, label synthetic content</text>
<rect class="bxo" x="16" y="196" width="448" height="42" rx="5"/>
<text x="30" y="216">Minimal risk</text>
<text class="s m" x="30" y="231">ordinary product, privacy and safety rules</text>
<text class="s m" x="16" y="266">More risk → more evidence, more oversight, more audit. Classification decides the controls.</text>
<text class="s m" x="16" y="286">Sector rules (finance, health, employment) stack on top.</text>
</svg>
<figcaption>Risk tiers are a control dial: the higher the tier, the more documentation, testing, oversight and audit you must be able to produce.</figcaption>
</figure>

### 3.5 Governance as a paved road

The classic failure is governance as a **gate at the end**: a committee reviews a model two weeks before launch, asks for documents nobody prepared, and approves with a rubber stamp. Better:

- **Embed controls in the platform**: the registry requires a model card; the pipeline runs the eval suite; the deploy gate checks the risk tier and the approvals; the audit log is automatic.
- **Classify early**: a short questionnaire at project start decides the tier and therefore the controls.
- **Tier the effort**: not every model needs a full validation. A spam filter and a credit model are not the same.
- **Keep evidence as a by-product**: metrics, data versions, approvals and logs are captured by the pipeline, not reconstructed later.
- **Review by exception**: humans look at high-risk changes and failed gates, not at every notebook.
- **Practice the incident**: a kill switch you never tested is not a kill switch.

**GenAI adds governance questions**: which foundation model and version, which prompts, which retrieval data, what PII goes in, what outputs are logged, how agents are permissioned, how hallucinations are measured, and who is accountable when an agent acts. The answer is the same shape: inventory, versioning, evaluation, guardrails, human oversight, logging, and an incident path.

---

## Sources

- Martin Fowler, [Platform prerequisites](https://martinfowler.com/articles/platform-prerequisites.html)
- Martin Fowler / Evan Bottcher, [Talk about platforms](https://martinfowler.com/articles/talk-about-platforms.html)
- Thoughtworks, [Infrastructure as Product](https://www.thoughtworks.com/insights/articles/infrastructure-as-product)
- [Team Topologies: key concepts](https://teamtopologies.com/key-concepts)
- [Backstage: what is Backstage](https://backstage.io/docs/overview/what-is-backstage)
- [Kubeflow introduction](https://www.kubeflow.org/docs/started/introduction/)
- [Feast documentation](https://docs.feast.dev/)
- [MLflow documentation](https://mlflow.org/docs/latest/index.html)
- [Databricks machine learning documentation](https://docs.databricks.com/aws/en/machine-learning/)
- Google Cloud, [MLOps: Continuous delivery and automation pipelines in ML](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [platformengineering.org, What is platform engineering?](https://platformengineering.org/blog/what-is-platform-engineering)
- [CNCF Platform Engineering maturity model](https://tag-app-delivery.cncf.io/whitepapers/platform-eng-maturity-model/)
- [internaldeveloperplatform.org, What is an IDP?](https://internaldeveloperplatform.org/what-is-an-internal-developer-platform/)
- Chip Huyen, [Why data scientists shouldn't need to know Kubernetes](https://huyenchip.com/2021/09/13/data-science-infrastructure.html)
- Chip Huyen, [Self-serve feature platforms](https://huyenchip.com/2023/01/08/self-serve-feature-platforms.html)
- Chip Huyen, [Building a generative AI platform](https://huyenchip.com/2024/07/25/genai-platform.html)
- Chip Huyen, [Data distribution shifts and monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
- Eugene Yan, [Feature stores: a hierarchy of needs](https://eugeneyan.com/writing/feature-stores.md)
- Eugene Yan, [6 little-known challenges after deploying ML](https://eugeneyan.com/writing/challenges-after-deploying-machine-learning.md)
- Martin Fowler et al., [Continuous delivery for machine learning (CD4ML)](https://martinfowler.com/articles/cd4ml.html)
- Uber, [Michelangelo: Uber's machine learning platform](https://www.uber.com/blog/michelangelo-machine-learning-platform/)
- Martin Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf) (NeurIPS 2015)
- E. Breck et al., [The ML Test Score](https://research.google/pubs/pub46555/) (IEEE Big Data 2017)
- M. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
- T. Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)
- [EU AI Act high-level summary](https://artificialintelligenceact.eu/high-level-summary/)
- [OECD AI Principles](https://oecd.ai/en/ai-principles)
