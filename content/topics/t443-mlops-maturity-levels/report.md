# 443 — MLOps Maturity Levels

**Part:** 12 MLOps > Why MLOps Exists — The Lifecycle and Its Debts > MLOps Maturity Levels
**Status:** done
**Started:** 2026-12-22
**Method:** Primary vendor docs and research papers → cross-read → notes → report

## What we are looking at

“MLOps maturity” is a compressed answer to two different questions:

1. **Automation:** how much of the ML lifecycle runs without a human?
2. **Platform:** who owns the shared system that lets teams do that repeatedly?

The best-known model, Google Cloud's, answers the first question with three levels: **0 manual process**, **1 ML pipeline automation**, **2 CI/CD pipeline automation**. Microsoft stretches the same axis to five levels (0–4), AWS to four phases (Initial, Repeatable, Reliable, Scalable), and GigaOm to five levels scored across strategy, architecture, modeling, processes and governance. Gartner scores AI maturity across seven pillars in five stages. The ML Test Score turns it into 28 checks in four areas. The CNCF platform engineering maturity model scores five aspects of a platform team on four levels each.

They are all descendants of the Software Capability Maturity Model. The SEI began the process maturity framework in 1986, published the CMM for Software in 1991, version 1.1 in 1993, and CMMI in 2000. Watts Humphrey adapted Philip Crosby's quality maturity grid from *Quality Is Free* (1979) (Paulk, “A History of the Capability Maturity Model for Software”, 2009: https://personal.utdallas.edu/~mcp130030/papers/p2009c.pdf). The five-level shape, and the word “maturity”, come from there. That ancestry explains both the appeal (a shared vocabulary) and the danger (a number that gets gamed).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Five maturity rungs. At level 0 a person trains, deploys and watches the model and the system does nothing. At level 1 the pipeline trains, validates and deploys the model, but a person still changes and deploys the pipeline. At level 2 the pipeline is tested and deployed like code. At level 3 drift detection retrains and rolls back automatically. At level 4 the platform does the work and a person only describes the model.">
<text class="h" x="16" y="20">Who does the work at each rung</text>
<text class="s m" x="60" y="38" text-anchor="middle">level</text>
<text class="s m" x="116" y="38">you</text>
<text class="s m" x="260" y="38">the system</text>
<rect class="bxw" x="16" y="46" width="88" height="36" rx="4"/>
<text class="s mono" x="60" y="68" text-anchor="middle">L0 manual</text>
<text class="s" x="116" y="68">train, deploy, watch</text>
<text class="s m" x="260" y="68">nothing</text>
<line class="gr" x1="16" y1="90" x2="464" y2="90"/>
<rect class="bx" x="16" y="98" width="88" height="36" rx="4"/>
<text class="s mono" x="60" y="120" text-anchor="middle">L1 pipeline</text>
<text class="s" x="116" y="120">change the pipeline</text>
<text class="s m" x="260" y="120">train, validate, deploy</text>
<line class="gr" x1="16" y1="142" x2="464" y2="142"/>
<rect class="bxa" x="16" y="150" width="88" height="36" rx="4"/>
<text class="s mono" x="60" y="172" text-anchor="middle">L2 CI/CD</text>
<text class="s" x="116" y="172">review the change</text>
<text class="s m" x="260" y="172">test + deploy pipeline</text>
<line class="gr" x1="16" y1="194" x2="464" y2="194"/>
<rect class="bxa" x="16" y="202" width="88" height="36" rx="4"/>
<text class="s mono" x="60" y="224" text-anchor="middle">L3 closed loop</text>
<text class="s" x="116" y="224">set thresholds</text>
<text class="s m" x="260" y="224">detect, retrain, roll back</text>
<line class="gr" x1="16" y1="246" x2="464" y2="246"/>
<rect class="bxo" x="16" y="254" width="88" height="36" rx="4"/>
<text class="s mono" x="60" y="276" text-anchor="middle">L4 platform</text>
<text class="s" x="116" y="276">describe the model</text>
<text class="s m" x="260" y="276">the rest, self-service</text>
<text class="s m" x="16" y="318">Each rung moves work from a person into a pipeline, then into a platform.</text>
</svg>
<figcaption>The same ladder read as a shift of work: people run steps, then a pipeline runs them, then a platform lets other teams run them without inventing them again.</figcaption>
</figure>

## Why maturity models exist at all

A maturity model is an ordinal map of capabilities. It is not a law, and it is not a measurement instrument in the way a benchmark is. Its three honest uses are: a shared vocabulary (“we are at level 1 with monitoring still manual”), a diagnostic (what is missing?), and a planning device (what is the next cheapest capability?).

The models split into two families, and most confusion comes from mixing them:

- **Staged models** compress maturity into one rung: Google 0/1/2, AWS's four phases, Microsoft's 0–4. They assume a sequence and tell you what to build next.
- **Profile models** keep several aspects apart and score each: the ML Test Score's four areas, GigaOm's five dimensions, Gartner's seven pillars, the CNCF platform model's five aspects. They assume aspects move independently and tell you where you are uneven.

GigaOm states the staged view bluntly: “As a general principle of maturity models, an organization cannot skip levels in any category nor advance in one category well beyond the others” (GigaOm, *Delivering on the Vision of MLOps*, https://research.gigaom.com/report/delivering-on-the-vision-of-mlops/). Microsoft's own page says the opposite about practice: an organization “often shows characteristics of more than one level at the same time. Treat the progression between levels as a continuum” (Azure Architecture Center, *MLOps maturity model*, https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model). Both are right about different things: the *dependency order* is real (you cannot do model CI before you can train reproducibly), but the *score* is not one number.

Microsoft's Research paper on ML engineering makes the descriptive intent explicit: the six dimensions it measured (defined goals, consistent implementation, documentation, automation, measurement, continuous improvement) were “rather than being prescriptive … descriptive” and only “loosely based on the concepts behind the Capability Maturity Model” (Amershi et al., *Software Engineering for Machine Learning: A Case Study*, ICSE 2019: https://www.microsoft.com/en-us/research/wp-content/uploads/2019/03/amershi-icse-2019_Software_Engineering_for_Machine_Learning.pdf).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two ways to draw the same team. On the left a staged model with four rungs and a marker at level 1. On the right a profile with five bars: data 3, training 4, deploy 2, monitor 1, platform 2 out of 4, with monitoring marked as the weakest.">
<text class="h" x="16" y="20">Staged model</text>
<text class="s m" x="16" y="38">one number</text>
<rect class="bx" x="32" y="56" width="176" height="26" rx="4"/>
<text class="s mono" x="120" y="74" text-anchor="middle">L3 optimizing</text>
<rect class="bx" x="32" y="90" width="176" height="26" rx="4"/>
<text class="s mono" x="120" y="108" text-anchor="middle">L2 managed</text>
<rect class="bxa" x="32" y="124" width="176" height="26" rx="4"/>
<text class="s mono" x="120" y="142" text-anchor="middle">L1 defined</text>
<circle class="fa" cx="216" cy="137" r="4"/>
<text class="s ac" x="226" y="141">you</text>
<rect class="bx" x="32" y="158" width="176" height="26" rx="4"/>
<text class="s mono" x="120" y="176" text-anchor="middle">L0 ad hoc</text>
<text class="h" x="250" y="20">Profile model</text>
<text class="s m" x="250" y="38">a shape</text>
<text class="s" x="250" y="68">data</text>
<rect class="bxa" x="330" y="54" width="82.5" height="18"/>
<text class="s" x="420" y="68">3</text>
<text class="s" x="250" y="98">training</text>
<rect class="bxa" x="330" y="84" width="110" height="18"/>
<text class="s" x="448" y="98">4</text>
<text class="s" x="250" y="128">deploy</text>
<rect class="bxa" x="330" y="114" width="55" height="18"/>
<text class="s" x="393" y="128">2</text>
<text class="s" x="250" y="158">monitor</text>
<rect class="bxw" x="330" y="144" width="27.5" height="18"/>
<text class="s wa" x="365" y="158">1</text>
<text class="s" x="250" y="188">platform</text>
<rect class="bxa" x="330" y="174" width="55" height="18"/>
<text class="s" x="393" y="188">2</text>
<path class="lw dash" d="M357.5,48 V200"/>
<text class="s wa" x="362" y="214">weakest</text>
<line class="gr" x1="330" y1="204" x2="440" y2="204"/>
<text class="s m" x="330" y="220" text-anchor="middle">0</text>
<text class="s m" x="385" y="220" text-anchor="middle">2</text>
<text class="s m" x="440" y="220" text-anchor="middle">4</text>
<text class="s m" x="16" y="252">Same team in both pictures: L1 overall, monitoring still at L0.</text>
<text class="s m" x="16" y="270">The profile tells you what to fix next; the stage tells you what to say out loud.</text>
</svg>
<figcaption>A staged model collapses everything to one rung; a profile keeps the aspects apart, and the weakest one is the real constraint.</figcaption>
</figure>

## Ad-hoc to systematic evolution

Google Cloud's three levels are the cleanest spine because each one changes *what is released*, not just how often.

### Level 0 — manual, script-driven, interactive

Everything is manual: data analysis, preparation, training, validation, and the handoff to whoever serves the model. The process “is usually driven by experimental code that is interactively written and executed in notebooks by data scientists, until a workable model is produced” (Google Cloud, *MLOps: Continuous delivery and automation pipelines in machine learning*, https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Releases are infrequent (a couple per year), there is no CI and no CD, deployment means the prediction service only, and there is “lack of active performance monitoring”.

The failure mode is not a crash. The model keeps returning valid JSON while the world moves. That is the fraud model approving twice as many fraudulent transactions, or the recommender serving last season's taste. Google's advice to a level 0 team is not “buy a platform”: it is monitor the model in production, retrain frequently, and keep experimenting with new implementations.

### Level 1 — ML pipeline automation (continuous training)

The goal is continuous training: the pipeline that produces the model runs automatically, with automated data and model validation, pipeline triggers, and metadata management. The key sentence is that at level 1 “you deploy a whole training pipeline, which automatically and recurrently runs to serve the trained model as the prediction service” (Google Cloud, same page, paraphrase of the “Pipeline deployment” characteristic).

What must exist for level 1 to be real:

- **Modular, containerized components** so each step has its own environment and can be reused.
- **Data validation** (schema skew, distribution skew) *before* training, so a bad batch stops the run instead of poisoning the model.
- **Model validation** against the current production model, including per-segment checks.
- **A feature store** (optional, but the standard way to avoid training-serving skew).
- **A metadata store** recording pipeline versions, parameters, artifacts, and evaluation metrics.
- **Triggers**: on demand, on a schedule, on new data, on performance degradation, or on drift.

The subtle point: level 1 automates *training and model deployment*, but the pipeline itself is still changed by a human. Google explicitly says that if new pipeline implementations are infrequent you usually “manually test the pipeline and its components” and “manually deploy new pipeline implementations”. A team can be level 1 forever and still be unable to roll out a pipeline change safely.

### Level 2 — CI/CD pipeline automation

Now the pipeline is a software artifact. Its code, model code and configuration go through the same CI/CD discipline as an application: build, unit tests, integration tests, package, deploy to test/pre-production, then promote. Google lists six stages: development and experimentation, pipeline continuous integration, pipeline continuous delivery, automated triggering, model continuous delivery, and monitoring.

The difference from level 1 is easy to state and hard to do: at level 1 you automate the *model* build; at level 2 you automate the *pipeline* build. The test suite at level 2 includes tests that the training converges, that no NaNs appear, that each component produces its expected artifacts, and that components integrate. Monitoring then closes the loop: drift or a performance drop triggers the pipeline or a new experiment cycle.

### Beyond level 2

Google stops at 2, but the other models keep going, and the later rungs are mostly about *operations and platform* rather than more YAML:

- **Continuous monitoring and closed-loop retraining** (Microsoft level 4, AWS “Reliable”, GigaOm level 3–4): drift or regression signals trigger retraining, promotion is policy-based, and rollback is automatic.
- **Platform and self-service** (Microsoft level 4's “full MLOps automated operations”, AWS “Scalable” templates, CNCF's levels 3–4): a product team can get a model from code to production without a ticket to the platform team.
- **Governance** (Gartner pillars, ModelOps): lineage, model cards, approvals, audit trails, and regulatory evidence are part of the system, not a spreadsheet after the fact.

Google's own *Practitioners guide to MLOps* describes the lifecycle as seven processes (ML development, training operationalization, continuous training, model deployment, prediction serving, continuous monitoring, data and model management) and eleven capabilities (experimentation, data processing, model training, model evaluation, model serving, online experimentation, model monitoring, ML pipelines, model registry, dataset and feature repository, ML metadata and artifact tracking) (https://services.google.com/fh/files/misc/practitioners_guide_to_mlops_whitepaper.pdf). It also warns against adopting all of it at once: processes are “deployed in stages rather than all at once”, aligned with “business priorities and … technical and skills maturity”.

| What changes | L0 manual | L1 pipeline | L2 CI/CD | L3+ platform / closed loop |
|---|---|---|---|---|
| Released artifact | a model file | the training pipeline | the pipeline and its config | a self-service capability |
| Trigger | a person | schedule or new data | commit, schedule or drift | policy plus drift |
| Test | none | data and model validation | plus pipeline unit and integration tests | plus platform SLOs and policy |
| Feedback | anecdotes | dashboards | alerts → retrain | automatic retrain and rollback |
| Owner | the data scientist | the ML team | a cross-functional team | platform team plus product teams |
| Typical failure | silent rot | pipeline changes are scary | platform is a bottleneck | platform nobody uses |

## The level is the weakest link

The ML Test Score makes the strongest case for reading maturity as a minimum rather than an average. It defines 28 tests in four sections of seven: features and data, model development, ML infrastructure, and monitoring. Each test earns 0.5 for being run manually with documented results and 1 for being automated and repeated. Then “the final ML Test Score is computed by taking the *minimum* of the scores aggregated for each of the 4 sections” (Breck et al., *The ML Test Score*, IEEE BigData 2017: https://research.google.com/pubs/archive/45742.pdf).

The reason is stated in the paper's framing: a team should not be able to compensate for having no monitoring with excellent model tests. That is exactly the failure mode of maturity-as-scoreboard: it rewards the visible, fun work (model experiments) and hides the unglamorous work (monitoring, data validation) that keeps the system alive.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Four bars for the four ML Test Score sections: features and data 4.0, model development 5.5, ML infrastructure 5.0, monitoring 1.5 out of 7. A dashed line at 1.5 marks the final score, which is the minimum, not the average.">
<text class="h" x="16" y="20">ML Test Score: the weakest section sets it</text>
<text class="s" x="16" y="64">features + data</text>
<rect class="bxa" x="120" y="48" width="182.9" height="24"/>
<text class="s" x="311" y="65">4.0</text>
<text class="s" x="16" y="102">model dev</text>
<rect class="bxa" x="120" y="86" width="251.4" height="24"/>
<text class="s" x="379" y="103">5.5</text>
<text class="s" x="16" y="140">ML infra</text>
<rect class="bxa" x="120" y="124" width="228.6" height="24"/>
<text class="s" x="356" y="141">5.0</text>
<text class="s" x="16" y="178">monitoring</text>
<rect class="bxw" x="120" y="162" width="68.6" height="24"/>
<text class="s wa" x="197" y="179">1.5</text>
<path class="lw dash" d="M188.6,36 V205"/>
<text class="s wa" x="194" y="201">score = min = 1.5</text>
<line class="gr" x1="120" y1="210" x2="440" y2="210"/>
<text class="s m" x="120" y="228" text-anchor="middle">0</text>
<text class="s m" x="165.7" y="228" text-anchor="middle">1</text>
<text class="s m" x="211.4" y="228" text-anchor="middle">2</text>
<text class="s m" x="257.1" y="228" text-anchor="middle">3</text>
<text class="s m" x="302.9" y="228" text-anchor="middle">4</text>
<text class="s m" x="348.6" y="228" text-anchor="middle">5</text>
<text class="s m" x="394.3" y="228" text-anchor="middle">6</text>
<text class="s m" x="440" y="228" text-anchor="middle">7</text>
<text class="s m" x="16" y="258">Better monitoring buys more than another round of model tests.</text>
</svg>
<figcaption>The weakest section caps the score: 5.5 on model development cannot rescue 1.5 on monitoring.</figcaption>
</figure>

## Platform maturity

The second axis is organizational. Evan Bottcher's definition is the one the platform engineering community converged on: “A digital platform is a foundation of self-service APIs, tools, services, knowledge and support which are arranged as a compelling internal product. Autonomous delivery teams can make use of the platform to deliver product features at a higher pace, with reduced co-ordination” (Martin Fowler, *What I Talk About When I Talk About Platforms*, 2018: https://martinfowler.com/articles/talk-about-platforms.html).

Two ideas from Team Topologies sharpen it. The **platform team** exists to reduce the cognitive load of stream-aligned teams, and its interaction mode should be **X-as-a-Service** once the platform is mature enough; collaboration mode is a temporary way to build the thing (https://martinfowler.com/bliki/TeamTopologies.html). The **thinnest viable platform** (TVP) is the smallest set of APIs, documentation and tools that accelerates teams; it evolves as third-party services improve. Platform is a product, not a mandate.

The CNCF Platform Engineering Maturity Model is the profile model for this axis. It scores five aspects on four levels:

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A grid of five platform aspects by four maturity levels. Investment goes from side project to dedicated team, as a product, ecosystem. Adoption goes from whoever asks to mandated, users ask, co-created. Interfaces go from scripts and tickets to standard CLI, self-service, invisible. Operations goes from by request to tracked, enabled, managed. Measurement goes from anecdotes to basic metrics, insights, quantitative and qualitative. The scalable column is highlighted.">
<text class="h" x="16" y="20">Platform maturity: five aspects, four levels</text>
<text class="s m" x="143" y="46" text-anchor="middle">Provisional</text>
<text class="s m" x="237" y="46" text-anchor="middle">Operational</text>
<text class="s m" x="331" y="46" text-anchor="middle">Scalable</text>
<text class="s m" x="425" y="46" text-anchor="middle">Optimizing</text>
<text class="s" x="8" y="79">Investment</text>
<rect class="bx" x="96" y="54" width="94" height="44" rx="4"/>
<text class="s" x="143" y="72" text-anchor="middle">side</text>
<text class="s" x="143" y="88" text-anchor="middle">project</text>
<rect class="bx" x="190" y="54" width="94" height="44" rx="4"/>
<text class="s" x="237" y="72" text-anchor="middle">dedicated</text>
<text class="s" x="237" y="88" text-anchor="middle">team</text>
<rect class="bxa" x="284" y="54" width="94" height="44" rx="4"/>
<text class="s" x="331" y="72" text-anchor="middle">as a</text>
<text class="s" x="331" y="88" text-anchor="middle">product</text>
<rect class="bx" x="378" y="54" width="94" height="44" rx="4"/>
<text class="s" x="425" y="79" text-anchor="middle">ecosystem</text>
<text class="s" x="8" y="131">Adoption</text>
<rect class="bx" x="96" y="106" width="94" height="44" rx="4"/>
<text class="s" x="143" y="124" text-anchor="middle">whoever</text>
<text class="s" x="143" y="140" text-anchor="middle">asks</text>
<rect class="bx" x="190" y="106" width="94" height="44" rx="4"/>
<text class="s" x="237" y="131" text-anchor="middle">mandated</text>
<rect class="bxa" x="284" y="106" width="94" height="44" rx="4"/>
<text class="s" x="331" y="131" text-anchor="middle">users ask</text>
<rect class="bx" x="378" y="106" width="94" height="44" rx="4"/>
<text class="s" x="425" y="131" text-anchor="middle">co-created</text>
<text class="s" x="8" y="183">Interfaces</text>
<rect class="bx" x="96" y="158" width="94" height="44" rx="4"/>
<text class="s" x="143" y="176" text-anchor="middle">scripts,</text>
<text class="s" x="143" y="192" text-anchor="middle">tickets</text>
<rect class="bx" x="190" y="158" width="94" height="44" rx="4"/>
<text class="s" x="237" y="176" text-anchor="middle">standard</text>
<text class="s" x="237" y="192" text-anchor="middle">CLI</text>
<rect class="bxa" x="284" y="158" width="94" height="44" rx="4"/>
<text class="s" x="331" y="176" text-anchor="middle">self-</text>
<text class="s" x="331" y="192" text-anchor="middle">service</text>
<rect class="bx" x="378" y="158" width="94" height="44" rx="4"/>
<text class="s" x="425" y="183" text-anchor="middle">invisible</text>
<text class="s" x="8" y="235">Operations</text>
<rect class="bx" x="96" y="210" width="94" height="44" rx="4"/>
<text class="s" x="143" y="235" text-anchor="middle">by request</text>
<rect class="bx" x="190" y="210" width="94" height="44" rx="4"/>
<text class="s" x="237" y="235" text-anchor="middle">tracked</text>
<rect class="bxa" x="284" y="210" width="94" height="44" rx="4"/>
<text class="s" x="331" y="235" text-anchor="middle">enabled</text>
<rect class="bx" x="378" y="210" width="94" height="44" rx="4"/>
<text class="s" x="425" y="235" text-anchor="middle">managed</text>
<text class="s" x="8" y="287">Measurement</text>
<rect class="bx" x="96" y="262" width="94" height="44" rx="4"/>
<text class="s" x="143" y="287" text-anchor="middle">anecdotes</text>
<rect class="bx" x="190" y="262" width="94" height="44" rx="4"/>
<text class="s" x="237" y="280" text-anchor="middle">basic</text>
<text class="s" x="237" y="296" text-anchor="middle">metrics</text>
<rect class="bxa" x="284" y="262" width="94" height="44" rx="4"/>
<text class="s" x="331" y="287" text-anchor="middle">insights</text>
<rect class="bx" x="378" y="262" width="94" height="44" rx="4"/>
<text class="s" x="425" y="280" text-anchor="middle">quant +</text>
<text class="s" x="425" y="296" text-anchor="middle">qual</text>
<text class="s m" x="16" y="330">Each aspect moves on its own, and each level up costs more people and money.</text>
</svg>
<figcaption>The CNCF model asks five separate questions; a team can be “as a product” on investment and still “by request” on operations.</figcaption>
</figure>

The model's own warnings are the important part: “Each additional level of maturity is accompanied by greater requirements for funding and people's time. Therefore, reaching the highest level should not be a goal in itself”, and no level is “inherently good or bad, only contextual to the team's goals” (CNCF, *Platform Engineering Maturity Model*: https://tag-app-delivery.cncf.io/whitepapers/platform-eng-maturity-model).

For an ML platform, the five aspects translate almost directly:

- **Investment:** a data scientist's scripts → a dedicated ML platform team → a team funded like a product → an ecosystem of embedded specialists.
- **Adoption:** teams use it because they heard about it → because leadership mandated it → because it is genuinely easier → because teams contribute features back.
- **Interfaces:** wiki + ticket → a standard CLI/SDK → a self-service portal/API → invisible, integrated into the tools people already use.
- **Operations:** fixed per request → tracked backlog → centrally enabled capabilities → managed services with clear shared responsibility.
- **Measurement:** anecdotes → basic usage metrics → insight into what accelerates teams → both quantitative and qualitative evidence.

The evidence on whether platforms help is more mixed than the enthusiasm suggests. DORA's 2024 report found 89% of respondents using an internal developer platform, a 6% productivity gain at team level when the organization has a dedicated platform team, and a 5% productivity improvement when users can complete tasks without an enabling team. But it also found an 8% decrease in throughput among platform users compared with non-users, and warned that mandating the platform for the whole application lifecycle can hurt (DORA, *Accelerate State of DevOps 2024*: https://dora.dev/research/2024/dora-report/). A platform is a coordination-cost bet: it pays when it removes more work than it adds.

## Reading a level honestly

A practical assessment, in order:

1. **Score the weakest area first.** Use the ML Test Score's four sections (data, model, infra, monitoring) or a profile model's aspects. Do not average.
2. **Ask what is released, not what is installed.** “We have MLflow” is a tool. “A model can go from commit to production with tests and rollback” is a capability.
3. **Ask who is on call.** If the answer is “the data scientist who trained it”, you are at level 0–1 in operations regardless of your orchestration.
4. **Ask how a pipeline change ships.** If it requires SSH and a cron edit, you are level 1 even if models deploy automatically.
5. **Ask what happens after a bad release.** Canary, rollback, alert, retrain? If not, you are not at level 2+.
6. **Ask whether the platform has users, not customers.** Who chooses it, who complains about it, who contributes to it?

The common false positives:

- **Tool maturity mistaken for process maturity.** A feature store, a registry and a Kubernetes cluster can coexist with a manual release process.
- **Model count mistaken for maturity.** Ten models on one manual pipeline is ten times the fragility, not level 4.
- **Automation of a bad process.** If the pipeline has no data validation, automating it just produces bad models faster.
- **Borrowed levels.** A level copied from a conference talk does not survive contact with your data, your regulators, or your team size.

The common false negatives are just as costly: a small team with two models and a well-tested manual process does not need a level 4 platform. Google's guide says level 0 can be sufficient when models rarely change; the Google whitepaper says continuous training and monitoring “might not be necessary if they are piloting a relatively small number of ML systems”.

## Failure modes and critiques

- **Level skipping.** The dependency order is real: CI for a pipeline you cannot reproduce is theater. GigaOm's warning about not skipping levels is about this.
- **One-size-fits-all.** A 2025 multi-case study of 14 companies lists the shortcomings of the Microsoft/Google/Amazon models: they assume the adopting company has the required size, infrastructure and budget, ignore external constraints such as regulation, and do not support skipping or prioritizing a stage (John et al., *An empirical guide to MLOps adoption*, Information and Software Technology 2025: https://www.sciencedirect.com/science/article/pii/S0950584925000643).
- **Data debt.** Maturity models usually focus on the pipeline; data quality is the most common hidden debt. Data cascades were reported by 92% of 53 practitioners in high-stakes AI projects, and 45.3% reported two or more (Sambasivan et al., *Data Cascades in High-Stakes AI*, CHI 2021: https://dl.acm.org/doi/10.1145/3411764.3445518).
- **The platform trap.** Building a beautiful platform nobody uses, or mandating it. Team Topologies' point is cognitive load reduction; if the platform adds a second way of working, it failed.
- **Scoreboard pressure.** Once a level becomes a target, teams optimize the number: rename a process “automated”, buy a tool, claim a level. Maturity should change what you can do, not what you can claim.
- **Research gap.** A 2022 systematic review (1905 papers found, 30 selected) concluded that MLOps is “still in its initial stage” and found only four papers with maturity models, none of which directly assessed MLOps maturity (Lima, Monteiro, Furtado, ICEIS 2022: https://www.scitepress.org/Papers/2022/109973/109973.pdf).

## The single fact

**MLOps maturity is not one number: it is the weakest of several capabilities (data, model, infrastructure, monitoring, platform) on the path from a manual notebook to a self-service platform, and the honest use of a level is to pick what to fix next, not to claim a badge.**

## What is still missing

- A validated, open MLOps maturity instrument. The ML Test Score is the closest, and it is a rubric, not a certification.
- Evidence on platform ROI: DORA's data is mixed, and vendor maturity claims are rarely independent.
- The GenAI/LLM extension (prompt lifecycle, evaluation, RAG, safety, token cost), which Microsoft adds as “GenAIOps” rather than replacing MLOps levels (https://learn.microsoft.com/en-us/azure/machine-learning/prompt-flow/concept-llmops-maturity).

## Next targets

- 444: ML Technical Debt
- 445: Reference texts
- 446: The Running Example: BiteBridge

## Sources

Primary:

- Google Cloud, *MLOps: Continuous delivery and automation pipelines in machine learning*: https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- Google Cloud, *Practitioners guide to MLOps* (2021): https://services.google.com/fh/files/misc/practitioners_guide_to_mlops_whitepaper.pdf
- Google Cloud, *AI Adoption Framework* (2020): https://services.google.com/fh/files/misc/ai_adoption_framework_whitepaper.pdf
- Microsoft Azure Architecture Center, *MLOps maturity model*: https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model
- AWS, *MLOps foundation roadmap* / *Scaling AI and ML for growth*: https://docs.aws.amazon.com/prescriptive-guidance/latest/strategy-unlock-value-data-financial-services/best-practices-ml-ops.html
- Breck et al., *The ML Test Score* (2017): https://research.google.com/pubs/archive/45742.pdf
- Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015): https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf
- Amershi et al., *Software Engineering for Machine Learning: A Case Study* (ICSE 2019): https://www.microsoft.com/en-us/research/wp-content/uploads/2019/03/amershi-icse-2019_Software_Engineering_for_Machine_Learning.pdf
- Sambasivan et al., *Data Cascades in High-Stakes AI* (CHI 2021): https://dl.acm.org/doi/10.1145/3411764.3445518
- CNCF, *Platform Engineering Maturity Model*: https://tag-app-delivery.cncf.io/whitepapers/platform-eng-maturity-model
- Bottcher, *What I Talk About When I Talk About Platforms* (2018): https://martinfowler.com/articles/talk-about-platforms.html
- DORA, *Accelerate State of DevOps 2024*: https://dora.dev/research/2024/dora-report/
- Paulk, *A History of the Capability Maturity Model for Software* (2009): https://personal.utdallas.edu/~mcp130030/papers/p2009c.pdf
- Sato, Wider, Windheuser, *Continuous Delivery for Machine Learning* (2019): https://martinfowler.com/articles/cd4ml.html
- ml-ops.org, *MLOps Principles*: https://ml-ops.org/content/mlops-principles

Secondary (used for the survey of models, cross-checked against primaries):

- GigaOm, *Delivering on the Vision of MLops* (2020): https://research.gigaom.com/report/delivering-on-the-vision-of-mlops/
- Gartner, *AI Maturity Model*: https://www.gartner.com/en/chief-information-officer/research/ai-maturity-model-toolkit
- ZenML, *Everything you ever wanted to know about MLOps maturity models* (2022): https://www.zenml.io/blog/everything-you-ever-wanted-to-know-about-mlops-maturity-models
- Lima, Monteiro, Furtado, *MLOps: Practices, Maturity Models, Roles, Tools, and Challenges* (ICEIS 2022): https://www.scitepress.org/Papers/2022/109973/109973.pdf
- John et al., *An empirical guide to MLOps adoption* (2025): https://www.sciencedirect.com/science/article/pii/S0950584925000643
