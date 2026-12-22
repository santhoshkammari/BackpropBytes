# 441 — From Notebook to Pipeline

**Part:** 12 MLOps
**Section:** Why MLOps Exists — The Lifecycle and Its Debts
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers and official tool docs → cross-check every number in a second source → point notes → report

## What we are looking at

The same Python can live in two very different artifacts.

A **notebook** is an interactive session with a memory: cells in document order, a kernel holding state between them, outputs saved as they looked when someone last ran things. It is built for a human in a loop, and it is excellent at that.

A **pipeline** is a program whose steps and edges are declared: stages with named inputs and outputs, arranged as a DAG, runnable from scratch by a machine with no human in the loop.

The move from one to the other is not "put the notebook in a nicer tool". It is a change of unit and contract:

- unit: the cell → the stage;
- source of truth: the history of interactions → the declaration of dependencies;
- guarantee: "it works if I run it in this order" → "it works if the machine runs it in dependency order, from nothing".

This note is about why that change is forced, what the pipeline actually is, and what the notebook is still for.

## The notebook is a REPL with a UI

Jupyter's own paper describes the notebook as a document format for publishing code, results and explanations in a form that is both readable and executable (Kluyver et al. 2016). The lineage is literate programming: Knuth's idea that a program should be written for humans to read, with code and prose woven together (Knuth 1984). That is a real strength, not a marketing line.

Mechanically, a notebook is a list of cells plus a kernel:

- the **kernel** is a live process with global state;
- a **cell** is code sent to that kernel, mutating the state;
- the **execution counter** (`In [17]`) is the kernel's running count, not the cell's position in the document.

So three orders exist at once, and nothing forces them to agree:

1. document order — what you see;
2. execution order — what actually happened;
3. kernel state — the accumulation of what happened.

Run cell 5, then edit cell 2 and run it again, and cell 5's displayed output may have been computed from a `df` that no longer exists anywhere in the file. The page is consistent; the kernel is not. This is **hidden state**, and Joel Grus's 2018 talk *I don't like notebooks* is the well-known version of the complaint.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Left: five notebook cells in document order. Right: the kernel execution counter ran 3, 1, 3, 5, 2, so cell 4 never ran. Below: kernel state is the result of that history, not of the page.">
<defs><marker id="t441a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The notebook records a history, not a program</text>
<text class="s m" x="20" y="44">what the page shows</text>
<text class="s m" x="260" y="44">what the kernel ran</text>
<rect class="bx" x="20" y="54" width="200" height="150" rx="5"/>
<text class="s mono" x="32" y="78">[1] df = read_csv()</text>
<text class="s mono" x="32" y="102">[2] df = clean(df)</text>
<text class="s mono" x="32" y="126">[3] x = df.dropna()</text>
<text class="s mono" x="32" y="150">[4] model.fit(x, y)</text>
<text class="s mono" x="32" y="174">[5] plot_auc(model)</text>
<text class="s m" x="32" y="196">saved outputs look fine</text>
<rect class="bxw" x="260" y="54" width="200" height="150" rx="5"/>
<text class="s mono" x="272" y="78">In [3] x = df.dropna()</text>
<text class="s mono" x="272" y="102">In [1] df = read_csv()</text>
<text class="s mono" x="272" y="126">In [3] x = df.dropna()</text>
<text class="s mono" x="272" y="150">In [5] plot_auc(model)</text>
<text class="s mono" x="272" y="174">In [2] df = clean(df)</text>
<text class="s wa" x="272" y="196">no [4]: model never fit</text>
<path class="ln" d="M240,129 H256" marker-end="url(#t441a)"/>
<rect class="bxa" x="20" y="230" width="440" height="70" rx="5"/>
<text class="h" x="36" y="254">kernel state = result of the history</text>
<text class="s" x="36" y="276">x cleaned twice; df in memory is from run 1</text>
<text class="s wa" x="36" y="294">rerun top to bottom and the output may change</text>
</svg>
<figcaption>The page and the execution are two different documents: only a clean top-to-bottom run makes them agree.</figcaption>
</figure>

The notebook is not a bad program. It is a REPL transcript that happens to have a UI, and it is judged by the wrong criteria when it is treated as source code.

## Measured: what notebooks actually contain

Pimentel, Murta, Braganholo and Freire (MSR 2019) collected about 1.4 million Jupyter notebooks from GitHub and tried to execute the valid Python ones in a clean environment. Of roughly 789,000 tested:

- **24.11%** executed without error;
- **4.03%** produced the same results as the saved outputs;
- the top failure causes were missing dependencies (29.23%, ImportError/ModuleNotFoundError), hidden state and out-of-order execution (14.53%, NameError), and missing data or absolute paths (12.59%, FileNotFoundError/IOError);
- **36.4%** of notebooks with an unambiguous execution order had cells executed out of order;
- **76.9%** had at least one skipped execution counter, a sign that cells were re-run or deleted after execution;
- only **1.54%** of the Python notebooks imported any known test module.

Caveats matter: GitHub notebooks are a biased sample (tutorials, homework, scraped copies), the authors rebuilt environments themselves, and "same results" is a strict test. But the direction is confirmed independently. Wang et al. (ASE 2020) took 936 published notebooks that were executable in principle and found **73%** would not reproduce with a straightforward top-to-bottom approach, because the intended order has to be inferred by a human.

The lesson is not "notebooks are bad". It is: **the notebook document does not contain enough information to rebuild what it displays.**

## Why a notebook cannot be the production artifact

Concretely, the format fights production in these places:

- **No parameters.** Values live in cells. Papermill exists to inject parameters into tagged cells, which is a patch over the missing interface.
- **No clean-state guarantee.** "Restart and run all" is a convention, not the execution model. The model is "whatever the kernel has seen".
- **No reviewable diff.** `.ipynb` is JSON with outputs and base64 images. Jupytext writes a text twin for clean diffs; nbstripout strips outputs before Git sees them. Both are workarounds for the same fact: the file is a container for state, not source.
- **No dependency declaration.** Imports are scattered across cells; nothing pins versions unless a human writes a requirements file.
- **No test boundary.** A notebook is one namespace. You cannot unit-test a cell without extracting it first.
- **No idempotence.** Running twice may append rows, refit on top of an old model, or overwrite the plot.
- **No partial rerun semantics.** If the feature code changes, what must rerun? The notebook has no answer; the kernel has an accident.
- **Outputs carry secrets and data.** Stripping before commit helps exactly until someone forgets once.

The deep version of the complaint: a notebook's real source is a history of interactions, and Git only versions the final text. Production needs a program whose source is a declaration.

## The pipeline: a program with declared edges

A **pipeline** is a DAG of stages. Each stage declares:

- inputs (dependencies: files, datasets, parameters),
- outputs (artifacts: files, models, metrics),
- the command that maps one to the other,
- and implicitly, the code and environment it runs in.

An orchestrator resolves the graph, runs the stages whose dependencies are ready, retries failures, and records what happened.

Different tools emphasize different parts of that definition, but the concept is the same:

- **Airflow** is task-centric: a DAG is a collection of tasks with dependencies, and an operator is a unit of work (Airflow docs).
- **DVC** is file-centric: stages in `dvc.yaml` with `cmd`, `deps`, `outs`, `params`; the DAG is derived from file dependencies and hashes are recorded in `dvc.lock` (DVC docs). Its docs call it a "Makefile for ML", which is the right mental model.
- **Kubeflow Pipelines** is container-centric: components compose into a pipeline, compiled to an IR YAML, executed on Kubernetes (Kubeflow docs).
- **Metaflow** is code-centric: a Flow class with `@step` methods, where every run's code, data and artifacts are versioned automatically (Metaflow docs; it was built at Netflix).

The invariant they share is the important part:

> A stage is a function from artifacts to artifacts, and its identity is the hash of its code, inputs and parameters.

That single property gives caching. Unchanged hash → reuse the output. Any input changed → rerun that stage and everything downstream. It also gives exact partial reruns, localized failures, retries, and a graph that doubles as documentation.

The cost is real: you write plumbing (stage boundaries, artifact storage, config), and a pipeline is a worse place to explore than a notebook. That is why the notebook does not die. It moves upstream.

## Decomposing the notebook into stages

For the fraud model, the usual cut:

1. **ingest** — raw files → immutable raw snapshot;
2. **validate** — schema and statistics; fail loudly, do not "fix" silently;
3. **split** — time-based for fraud, not random, because the future must not leak into the past;
4. **features** — fit on the training window only;
5. **train**;
6. **evaluate** — overall metrics and per-slice metrics;
7. **gate** — compare with the champion; pass or fail;
8. **register** — version plus metadata;
9. **deploy** — shadow, then canary.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="A notebook becomes a vertical chain of five stages: ingest, validate, features, train, evaluate, with a named artifact after each stage, then a gate and a model registry.">
<defs><marker id="t441b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One notebook becomes five stages</text>
<rect class="bxw" x="20" y="36" width="440" height="44" rx="5"/>
<text class="s mono" x="36" y="56">fraud.ipynb</text>
<text class="s" x="36" y="72">137 cells, one kernel, no declared inputs</text>
<path class="ln" d="M240,80 V96" marker-end="url(#t441b)"/>
<rect class="bx" x="110" y="100" width="170" height="34"/>
<text class="s mono" x="195" y="122" text-anchor="middle">ingest</text>
<path class="ln" d="M195,134 V146" marker-end="url(#t441b)"/>
<text class="s m" x="290" y="145">raw snapshot</text>
<rect class="bxo" x="110" y="150" width="170" height="34"/>
<text class="s mono" x="195" y="172" text-anchor="middle">validate</text>
<path class="ln" d="M195,184 V196" marker-end="url(#t441b)"/>
<text class="s m" x="290" y="195">clean + schema</text>
<rect class="bx" x="110" y="200" width="170" height="34"/>
<text class="s mono" x="195" y="222" text-anchor="middle">features</text>
<path class="ln" d="M195,234 V246" marker-end="url(#t441b)"/>
<text class="s m" x="290" y="245">features.parquet</text>
<rect class="bx" x="110" y="250" width="170" height="34"/>
<text class="s mono" x="195" y="272" text-anchor="middle">train</text>
<path class="ln" d="M195,284 V296" marker-end="url(#t441b)"/>
<text class="s m" x="290" y="295">model.pkl</text>
<rect class="bx" x="110" y="300" width="170" height="34"/>
<text class="s mono" x="195" y="322" text-anchor="middle">evaluate</text>
<path class="ln" d="M195,334 V350" marker-end="url(#t441b)"/>
<text class="s m" x="290" y="347">metrics.json</text>
<text class="s m" x="20" y="347">cache: code + inputs + params = hash</text>
<rect class="bxw" x="110" y="354" width="170" height="36"/>
<text class="s mono" x="195" y="377" text-anchor="middle">gate vs champion</text>
<rect class="bxo" x="300" y="354" width="160" height="36"/>
<text class="s mono" x="380" y="377" text-anchor="middle">registry fraud-v8</text>
<path class="ln" d="M280,372 H296" marker-end="url(#t441b)"/>
<text class="s m" x="110" y="410">fail: keep the champion, log why</text>
</svg>
<figcaption>The unit changes from a cell to a stage, and every edge becomes a named artifact that can be cached, tested and versioned.</figcaption>
</figure>

Rules for finding the cuts:

- One stage = one reason to rerun.
- Cut where the artifact has a name and a schema, something another stage can point at.
- Keep validation next to the data it validates.
- Never cross the split boundary with a fit.
- Make the gate a stage, not a human habit.

The test checklist falls out of the same decomposition. The **ML Test Score** (Breck et al. 2017) proposes 28 tests in four sections of seven: data tests, model tests, ML infrastructure tests, monitoring tests. Each test scores 0 (not applicable), 0.5 (manual) or 1 (automated), and the project's readiness is the **minimum** of the four section scores. A team with a perfect data suite and no monitoring cannot score well, which is the point: ML production readiness is limited by its weakest category, not its average.

## Orchestration, metadata, artifacts

A working platform has four parts, whatever the vendor calls them:

- **orchestrator/scheduler** — decides what runs next;
- **metadata store** — every run: id, parameters, code version, data version, metrics, status;
- **artifact store** — the actual files (datasets, models, plots), content-addressed or versioned;
- **execution environment** — a container or pinned environment per stage, because the environment is part of the computation.

Uber's Michelangelo (2017) is the canonical early description of the whole thing as one internal platform covering data management, training, evaluation, deployment, prediction and monitoring. Its value is not any single component; it is that a data scientist stops rebuilding the same six things for every project.

Metaflow approaches the same goal from the authoring side: keep the notebook-like experience, but version the code, data and artifacts of every step automatically, so the same flow runs on a laptop and in production (Metaflow docs).

## Tracking and the model registry

**Experiment tracking** records, per run: parameters, metrics, artifacts, code version, environment. MLflow is the reference open-source shape: Tracking, Projects, Models and Registry. Without it, experiments are named `final_v3_xgb_real.ipynb` and are unrecoverable a week later.

The **registry** is the transition from "an experiment" to "a product":

- immutable model **versions**;
- **aliases** or stages (`champion`, `challenger`, `canary`);
- **lineage** back to the run, the data and the code (MLflow registry docs);
- **metadata**: owner, approval, intended use, metrics.

Model Cards (Mitchell et al. 2019) add the human-facing document: intended use, performance disaggregated across groups, limitations, ethical considerations. A registry entry without a card is a file with a version number.

## Data versioning: the input nobody remembers

A model is a function of code, data, config, environment and seed. Most teams version code and forget the rest.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Five inputs, code commit, data hash, config YAML, environment image and seed, all feed one pipeline run that produces a model and its metrics. Missing any one means the model cannot be rebuilt.">
<defs><marker id="t441d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Five inputs, one artifact</text>
<rect class="bx" x="20" y="44" width="76" height="44"/>
<text class="h" x="58" y="64" text-anchor="middle">code</text>
<text class="s mono" x="58" y="80" text-anchor="middle">commit</text>
<rect class="bx" x="112" y="44" width="76" height="44"/>
<text class="h" x="150" y="64" text-anchor="middle">data</text>
<text class="s mono" x="150" y="80" text-anchor="middle">hash</text>
<rect class="bx" x="204" y="44" width="76" height="44"/>
<text class="h" x="242" y="64" text-anchor="middle">config</text>
<text class="s mono" x="242" y="80" text-anchor="middle">yaml</text>
<rect class="bx" x="296" y="44" width="76" height="44"/>
<text class="h" x="334" y="64" text-anchor="middle">env</text>
<text class="s mono" x="334" y="80" text-anchor="middle">image</text>
<rect class="bx" x="388" y="44" width="76" height="44"/>
<text class="h" x="426" y="64" text-anchor="middle">seed</text>
<text class="s mono" x="426" y="80" text-anchor="middle">42</text>
<path class="ln" d="M58,88 V116" marker-end="url(#t441d)"/>
<path class="ln" d="M150,88 V116" marker-end="url(#t441d)"/>
<path class="ln" d="M242,88 V116" marker-end="url(#t441d)"/>
<path class="ln" d="M334,88 V116" marker-end="url(#t441d)"/>
<path class="ln" d="M426,88 V116" marker-end="url(#t441d)"/>
<rect class="bxa" x="20" y="120" width="440" height="36" rx="5"/>
<text class="s mono" x="240" y="143" text-anchor="middle">pipeline run (stages + params)</text>
<path class="ln" d="M240,156 V176" marker-end="url(#t441d)"/>
<rect class="bxo" x="120" y="180" width="240" height="40" rx="5"/>
<text class="s mono" x="240" y="205" text-anchor="middle">model v8 + metrics</text>
<text class="s wa" x="20" y="248">version four of five and the fifth silently changes the result</text>
<text class="s m" x="20" y="272">missing data version = the model cannot be rebuilt</text>
</svg>
<figcaption>Reproducibility is a conjunction: code, data, config, environment and seed must all be recorded, and the weakest one sets the guarantee.</figcaption>
</figure>

Sculley et al. (NeurIPS 2015) name the consequences in *Hidden Technical Debt in Machine Learning Systems*:

- **CACE** — "Changing Anything Changes Everything". Tune one hyperparameter and every other conclusion shifts; change the data pipeline and the model changes silently.
- **Undeclared consumers** — another team reads your model's output and you do not know.
- **Hidden feedback loops** — the model's predictions become future training data.
- **Pipeline jungles** — data preparation grows into "a jungle of scrapes, joins, and sampling steps", often with intermediate outputs nobody owns.

Data versioning tools (DVC, LakeFS, Delta Lake, or plain immutable snapshots with hashes) solve storage. The discipline solves naming:

- every dataset has an immutable version and a hash;
- the pipeline records the exact version it read;
- the model records the pipeline run that produced it;
- nothing is deleted, only superseded.

The vocabulary is worth getting right because it is contested. ACM's artifact badging distinguishes **repeatability** (same team, same setup), **reproducibility** (different team, same setup, author artifacts) and **replicability** (different team, different setup, independent artifacts); in 2020 ACM swapped "reproduced" and "replicated" to align with NISO terminology. Peng (2011) makes the same distinction in computational science and argues reproducibility is the minimum standard for a published claim. Whatever the names, the question is always: **can someone else rebuild it, and can I rebuild it in six months?**

## CI/CD/CT: three pipelines, not one

Classic CI/CD tests code. ML has three changing inputs, so it needs three pipelines:

- **Code CI** — lint, unit tests, build the image, test the pipeline definition.
- **Data CI** — schema validation, distribution checks, drift and skew between training and serving, dataset versioning. TFDV (`validate_statistics` against a schema, with `previous_statistics` for drift and `serving_statistics` for skew) and Great Expectations (expectation suites plus checkpoints) are the standard open-source examples.
- **Model CI** — train, evaluate, compare with the champion, run slice tests, gate, register. This is the pipeline that decides whether a model ships.

**Continuous training (CT)** closes the loop: retrain on a trigger, not on a mood. Triggers are calendar, data volume, drift, or a measured performance drop.

Google Cloud's MLOps guide describes the maturity in three levels:

- **Level 0** — manual: notebook to production by hand, no pipeline automation.
- **Level 1** — pipeline automation plus continuous training.
- **Level 2** — full CI/CD for the pipeline itself, so a change to the pipeline is tested and deployed like code.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three pipelines side by side: code changes go through commit, tests and an image. Data changes go through new data, schema and a version. Model changes go through train, evaluate and a gate.">
<defs><marker id="t441c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three things change, so three pipelines</text>
<text class="s ac" x="20" y="71">code</text>
<rect class="bx" x="90" y="50" width="110" height="32"/>
<text class="s mono" x="145" y="71" text-anchor="middle">commit</text>
<rect class="bx" x="210" y="50" width="110" height="32"/>
<text class="s mono" x="265" y="71" text-anchor="middle">tests</text>
<rect class="bxa" x="330" y="50" width="110" height="32"/>
<text class="s mono" x="385" y="71" text-anchor="middle">image</text>
<path class="ln" d="M200,66 H206" marker-end="url(#t441c)"/>
<path class="ln" d="M320,66 H326" marker-end="url(#t441c)"/>
<text class="s ac" x="20" y="151">data</text>
<rect class="bx" x="90" y="130" width="110" height="32"/>
<text class="s mono" x="145" y="151" text-anchor="middle">new data</text>
<rect class="bx" x="210" y="130" width="110" height="32"/>
<text class="s mono" x="265" y="151" text-anchor="middle">schema</text>
<rect class="bxa" x="330" y="130" width="110" height="32"/>
<text class="s mono" x="385" y="151" text-anchor="middle">version</text>
<path class="ln" d="M200,146 H206" marker-end="url(#t441c)"/>
<path class="ln" d="M320,146 H326" marker-end="url(#t441c)"/>
<text class="s ac" x="20" y="231">model</text>
<rect class="bx" x="90" y="210" width="110" height="32"/>
<text class="s mono" x="145" y="231" text-anchor="middle">train</text>
<rect class="bx" x="210" y="210" width="110" height="32"/>
<text class="s mono" x="265" y="231" text-anchor="middle">evaluate</text>
<rect class="bxw" x="330" y="210" width="110" height="32"/>
<text class="s mono" x="385" y="231" text-anchor="middle">gate</text>
<path class="ln" d="M200,226 H206" marker-end="url(#t441c)"/>
<path class="ln" d="M320,226 H326" marker-end="url(#t441c)"/>
<text class="s m" x="20" y="272">continuous training triggers: calendar, volume, drift, performance</text>
</svg>
<figcaption>Code, data and models each need their own tests: only the model pipeline decides whether a model ships.</figcaption>
</figure>

CD4ML (Sato, Wider and Windheuser, 2019) is the same idea from the software-delivery side: model, data and code are all versioned artifacts moving through one delivery pipeline.

The **gate** is the heart of model CI. A new model is promoted only if it beats the champion on the primary metric, does not regress on any monitored slice, and passes latency and cost checks. Without a gate, continuous training just automates the production of unvetted models.

## Governance: the trail and the card

What an auditor actually asks, and what the pipeline can answer:

- Which model made this decision? → registry version plus deployment record.
- What was it trained on? → data version plus lineage.
- Who approved it? → gate record plus approval.
- How does it perform for this group? → slice metrics plus model card.
- Can you rebuild it? → code, data, config and environment hashes.
- When was it last validated? → dated evaluation run.

A notebook answers none of these from the outside. A pipeline answers most of them as a side effect, which is why MLOps adoption is faster in regulated industries than the pure engineering cost would justify.

## What to keep from the notebook (and how)

The notebook is still the best tool for the first 80% of the work: looking at data, finding mistakes, trying three models. Keep it, with rules.

- Rule et al. (2019), *Ten simple rules for writing and sharing computational analyses in Jupyter Notebooks*: factor out the analysis into functions and modules, do not hide state, restart and run all before sharing, keep outputs out of version control, pin dependencies.
- Sandve et al. (2013), *Ten simple rules for reproducible computational research*: track how results were produced, version everything, archive the exact environment, and share the analysis as one script or pipeline.
- Kluyver et al. (2016) make the same point from the Jupyter side: the notebook is a publishing format, and reproducibility needs the surrounding practices.

The bridge tools are worth knowing:

- **Jupytext** pairs a notebook with a `.py` or `.md` twin so review happens on a text diff;
- **nbstripout** removes outputs before Git records them;
- **Papermill** executes a notebook with parameters, which makes it usable as one pipeline stage;
- **nbdev** goes the whole way: notebooks are the source, and a library plus docs are exported from them.

The pragmatic pattern: notebook for exploration → extract functions into modules with tests → wire them into stages → keep a lab notebook for the next question. The notebook is the lab; the pipeline is the factory.

Grus's complaint is not that notebooks are useless. It is that they make bad engineering easy by hiding state. The pipeline is where you stop hiding it.

## Debt the pipeline does not pay off

Sculley et al. again: a pipeline turns a hidden jungle into a visible one, which is progress but not the end. Remaining debts:

- **Pipeline jungles** that survive because every stage "might be needed";
- **glue code** between tools;
- **dead experimental code paths** kept "just in case";
- **configuration debt** — thousands of lines of YAML that nobody can reason about;
- **CACE** — the evaluation you tuned on is now the evaluation you report;
- **abstraction debt** and undeclared consumers.

And automation has its own risk: a pipeline nobody monitors can produce bad models faster. Automation moves the bottleneck from "can we run it" to "can we trust the result", which is exactly why the evaluation and monitoring sections of the ML Test Score exist.

## The ladder

The path is a ladder, and each rung changes what you can prove, not just which tool you install:

- notebook on a laptop → you can show an output;
- scripts plus one pipeline → you can rebuild it;
- orchestrated and tracked → you can rebuild it and say exactly how;
- CI/CD plus continuous training → you can change it safely;
- self-serve platform → another team can do all of the above without you.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A ladder of five rungs: notebook on a laptop, scripts with one pipeline, orchestrated and tracked, CI/CD with retraining, and a self-serve platform. The first two are level 0, the third level 1, the fourth level 2.">
<defs><marker id="t441e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The ladder</text>
<rect class="bx" x="20" y="50" width="82" height="54" rx="5"/>
<text class="s" x="61" y="72" text-anchor="middle">notebook</text>
<text class="s m" x="61" y="90" text-anchor="middle">on a laptop</text>
<rect class="bx" x="112" y="50" width="82" height="54" rx="5"/>
<text class="s" x="153" y="72" text-anchor="middle">scripts</text>
<text class="s m" x="153" y="90" text-anchor="middle">one pipeline</text>
<rect class="bx" x="204" y="50" width="82" height="54" rx="5"/>
<text class="s" x="245" y="72" text-anchor="middle">orchestrated</text>
<text class="s m" x="245" y="90" text-anchor="middle">+ tracked</text>
<rect class="bx" x="296" y="50" width="82" height="54" rx="5"/>
<text class="s" x="337" y="72" text-anchor="middle">CI/CD</text>
<text class="s m" x="337" y="90" text-anchor="middle">+ retrain</text>
<rect class="bxo" x="388" y="50" width="82" height="54" rx="5"/>
<text class="s" x="429" y="72" text-anchor="middle">platform</text>
<text class="s m" x="429" y="90" text-anchor="middle">self-serve</text>
<path class="ln" d="M102,77 H108" marker-end="url(#t441e)"/>
<path class="ln" d="M194,77 H200" marker-end="url(#t441e)"/>
<path class="ln" d="M286,77 H292" marker-end="url(#t441e)"/>
<path class="ln" d="M378,77 H384" marker-end="url(#t441e)"/>
<text class="s m" x="61" y="126" text-anchor="middle">L0</text>
<text class="s m" x="153" y="126" text-anchor="middle">L0</text>
<text class="s m" x="245" y="126" text-anchor="middle">L1</text>
<text class="s m" x="337" y="126" text-anchor="middle">L2</text>
<text class="s m" x="429" y="126" text-anchor="middle">team</text>
<text class="s" x="20" y="156">L0 manual · L1 pipeline + continuous training · L2 CI/CD for the pipeline</text>
<text class="s m" x="20" y="180">each rung changes what you can prove, not the tool you install</text>
</svg>
<figcaption>The ladder is about guarantees: showing an output, rebuilding it, explaining how, changing it safely, and letting another team do it without you.</figcaption>
</figure>

Google's levels 0, 1 and 2 map onto the middle and top of that ladder. The bottom is not a failure; it is where every project starts, and where exploration belongs.

## Numbers worth keeping

| Claim | Number | Source |
| --- | --- | --- |
| Collected GitHub notebooks | ~1.4M | Pimentel et al., MSR 2019 |
| Executed without error | 24.11% | Pimentel et al., MSR 2019 |
| Produced the same results | 4.03% | Pimentel et al., MSR 2019 |
| Out-of-order cells (unambiguous order) | 36.4% | Pimentel et al., MSR 2019 |
| At least one skipped counter | 76.9% | Pimentel et al., MSR 2019 |
| Imported a test module | 1.54% | Pimentel et al., MSR 2019 |
| Published notebooks not reproducible top-to-bottom | 73% of 936 | Wang et al., ASE 2020 |
| ML Test Score tests | 28 = 4 sections × 7 | Breck et al., 2017 |
| MLOps maturity levels | 0, 1, 2 | Google Cloud MLOps guide |
| TFX time to production | months → weeks | TFX, KDD 2017 |

## Open questions

- How small should a stage be? The working rule is "one reason to rerun", but that is a judgement, not a measurement.
- Where should the gate live: in the pipeline, or in the deployment controller that owns promotion?
- How long do you keep every data version? Audit says forever; the storage bill disagrees.
- Does continuous training actually help, or does it just churn models? That needs an online experiment, not an offline metric.
- When is a scheduled, parameterized, tested notebook in production acceptable? Arguably it is a pipeline with a worse interface.
- How do you version prompts and LLM configuration? Same problem as data versioning, with a new kind of artifact.

## Sources

- Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 2015: https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
- Pimentel et al., *A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks*, MSR 2019: https://leomurta.github.io/papers/pimentel2019a.pdf · https://doi.org/10.1109/MSR.2019.00077
- Wang et al., *Assessing and Restoring Reproducibility of Jupyter Notebooks*, ASE 2020: https://doi.org/10.1145/3324884.3416585
- Grus, *I don't like notebooks*, 2018: https://www.youtube.com/watch?v=7jiPeIFXb6U
- Kluyver et al., *Jupyter Notebooks — a publishing format for reproducible computational workflows*, 2016: https://doi.org/10.3233/978-1-61499-649-1-87
- Knuth, *Literate Programming*, The Computer Journal 27(2), 1984: https://doi.org/10.1093/comjnl/27.2.97
- Rule et al., *Ten simple rules for writing and sharing computational analyses in Jupyter Notebooks*, PLOS Comput Biol 2019: https://doi.org/10.1371/journal.pcbi.1007007
- Sandve et al., *Ten Simple Rules for Reproducible Computational Research*, PLOS Comput Biol 2013: https://doi.org/10.1371/journal.pcbi.1003285
- Peng, *Reproducible Research in Computational Science*, Science 2011: https://doi.org/10.1126/science.1213847
- Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*, IEEE BigData 2017: https://doi.org/10.1109/BigData.2017.8258038
- Google Cloud, *MLOps: Continuous delivery and automation pipelines in machine learning*: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- Sato, Wider, Windheuser, *Continuous Delivery for Machine Learning (CD4ML)*, 2019: https://martinfowler.com/articles/cd4ml.html
- TFX, *TensorFlow Extended*, KDD 2017: https://doi.org/10.1145/3097983.3098021
- Uber Engineering, *Meet Michelangelo: Uber's Machine Learning Platform*, 2017: https://www.uber.com/blog/michelangelo-machine-learning-platform/
- Metaflow docs: https://docs.metaflow.org/introduction/what-is-metaflow
- Airflow docs: https://airflow.apache.org/docs/apache-airflow/stable/tutorial/fundamentals.html
- DVC docs, data pipelines: https://doc.dvc.org/start/data-pipelines/data-pipelines
- Kubeflow Pipelines docs: https://www.kubeflow.org/docs/components/pipelines/overview
- MLflow Model Registry docs: https://mlflow.org/docs/latest/ml/model-registry
- TFDV `validate_statistics`: https://www.tensorflow.org/tfx/data_validation/api_docs/python/tfdv/validate_statistics
- Great Expectations docs: https://docs.greatexpectations.io/docs/core/introduction/gx_overview
- Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019: https://arxiv.org/abs/1810.03993
- Zinkevich, *Rules of Machine Learning*: https://www.martin.zinkevich.org/rules_of_ml/rules_of_ml.pdf
- Winters, *Software Engineering at Google*, chapter 1: https://abseil.io/resources/swe-book/html/ch01.html
- Cookiecutter Data Science: https://cookiecutter-data-science.drivendata.org/
- Jupytext: https://jupytext.org/ · nbstripout: https://github.com/kynan/nbstripout · Papermill: https://papermill.readthedocs.io/ · nbdev: https://nbdev.fast.ai/
- ACM, *Artifact Review and Badging*: https://www.acm.org/publications/policies/artifact-review-and-badging-current
- Pineau et al., *Improving Reproducibility in Machine Learning Research*, JMLR 2021: https://jmlr.org/papers/volume22/20-303/20-303.pdf
