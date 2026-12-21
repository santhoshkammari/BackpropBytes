# 144 — Experiment tracking & reproducibility

**Part:** 04 Classical Machine Learning
**Section:** Model Selection, Hyperparameter Tuning & Experiment Tracking
**Status:** done
**Started:** 2026-12-21
**Method:** read the tracker docs (MLflow, W&B, Sacred, Hydra, Optuna, TensorBoard HParams, DVC), the randomness notes of the numerical stacks (PyTorch, cuBLAS, NumPy, Python, JAX) and the reproducibility literature (Pineau et al., ACM badging, Dodge et al., Raff, Bouthillier et al., Kapoor & Narayanan, Sculley et al.)
**Sources:** 9 groups, about 40 documents.

## What we are looking at

An experiment is one execution of a training or evaluation script with one fixed configuration. Tracking turns that execution into a record: the configuration, the code version, the data version, the environment, the seeds, and everything that came out (metrics, artifacts, logs). Reproducibility asks whether that record is enough to get the result again.

The vocabulary matters because the words get mixed up:
- **Repeatable** — the same team, same code, same environment, same data, gets the same result. This is "run it twice on my machine".
- **Reproducible** — a different team, using the same artifacts (code, data, environment), gets a result that agrees with the reported one.
- **Replicable** — a different team, with their own implementation or data, reaches the same conclusion.

Each level is a stronger claim. A run that ships a seed and a command line is usually repeatable at best. The ACM artifact badging scheme and the NeurIPS reproducibility checklist are two attempts to make these claims explicit and checkable.

Tracking pays off before any of that: you cannot do model selection without comparing runs, and you cannot compare runs you did not record. The tracker is the memory of the tuning loop.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Five inputs (code commit, config, data version, environment, seed) combine into one run record, which stores metrics, artifacts and logs.">
<defs><marker id="p144r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What one run must record</text>
<rect class="bx" x="20" y="40" width="180" height="32" rx="6"/><text class="s" x="110" y="61" text-anchor="middle">code · git commit</text>
<rect class="bx" x="20" y="80" width="180" height="32" rx="6"/><text class="s" x="110" y="101" text-anchor="middle">config · hyperparameters</text>
<rect class="bx" x="20" y="120" width="180" height="32" rx="6"/><text class="s" x="110" y="141" text-anchor="middle">data · version / hash</text>
<rect class="bx" x="20" y="160" width="180" height="32" rx="6"/><text class="s" x="110" y="181" text-anchor="middle">env · image digest</text>
<rect class="bx" x="20" y="200" width="180" height="32" rx="6"/><text class="s" x="110" y="221" text-anchor="middle">seed · every generator</text>
<path class="ln" d="M200,56 H205"/>
<path class="ln" d="M200,96 H205"/>
<path class="ln" d="M200,136 H205"/>
<path class="ln" d="M200,176 H205"/>
<path class="ln" d="M200,216 H205"/>
<path class="gr" d="M205,56 V216"/>
<path class="ln" d="M205,136 H218" marker-end="url(#p144r1)"/>
<rect class="bxa" x="220" y="96" width="120" height="80" rx="6"/>
<text class="h" x="280" y="128" text-anchor="middle">run record</text>
<text class="s" x="280" y="148" text-anchor="middle">id · status · time</text>
<path class="ln" d="M340,116 H350 V76 H358" marker-end="url(#p144r1)"/>
<path class="ln" d="M340,136 H358" marker-end="url(#p144r1)"/>
<path class="ln" d="M340,156 H350 V196 H358" marker-end="url(#p144r1)"/>
<rect class="bxo" x="360" y="60" width="140" height="32" rx="6"/><text class="s" x="430" y="81" text-anchor="middle">metrics · loss, acc</text>
<rect class="bxo" x="360" y="120" width="140" height="32" rx="6"/><text class="s" x="430" y="141" text-anchor="middle">artifacts · model</text>
<rect class="bxo" x="360" y="180" width="140" height="32" rx="6"/><text class="s" x="430" y="201" text-anchor="middle">logs · stdout</text>
<text class="s m" x="20" y="266">the seed is one field of this record, not the whole record</text>
</svg>
<figcaption>A tracked run is the tuple of its inputs and outputs; the seed is only one of the inputs.</figcaption>
</figure>

## Deep reads

### Source 1: https://mlflow.org/docs/latest/ml/tracking/ and .../tracking-api/ and .../autolog/ — MLflow Tracking
**URL:** https://mlflow.org/docs/latest/ml/tracking/
- MLflow Tracking organises work as **experiments** that contain **runs**. A run is one execution of a piece of code and is the unit you compare.
- Four things are attached to a run: **parameters** (key-value inputs, written once and immutable for that run), **metrics** (key-value numbers with a step and timestamp, updated as training progresses), **tags** (mutable key-value metadata) and **artifacts** (arbitrary files: model weights, plots, prediction files).
- The API mirrors that: `mlflow.start_run()`, `mlflow.log_param` / `log_params`, `mlflow.log_metric` / `log_metrics`, `mlflow.set_tag` / `set_tags`, `mlflow.log_artifact` / `log_artifacts`, `mlflow.log_input` for datasets.
- `mlflow.autolog()` (or a framework-specific `mlflow.pytorch.autolog()`) captures parameters, metrics and the model automatically. It is the low-effort floor; manual logging is what you add on top.
- MLflow writes **system tags** automatically: `mlflow.source.name`, `mlflow.source.type`, `mlflow.source.git.commit`, `mlflow.user`, `mlflow.runName`, `mlflow.project.entryPoint`. That git commit tag is the cheapest reproducibility win in the whole ecosystem.
- Metrics are append-only in time: logging `acc` at steps 1, 2, 3 stores three points, which is what makes learning curves possible.

### Source 2: https://mlflow.org/docs/latest/self-hosting/architecture/overview/ (backend store, artifact store) and .../ml/model-registry/ — the run-artifact model
**URL:** https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/
- A tracking deployment splits into two stores. The **backend store** holds run metadata: experiment and run ids, params, metrics, tags, dataset inputs. The **artifact store** holds the actual files, addressed by URI (local directory, S3, GCS, Azure Blob, HDFS).
- The default is a local `./mlruns` directory with a **SQLite** database (`mlflow.db`) as backend store; a shared deployment uses Postgres/MySQL plus an object store. The split matters because metadata is small and queried, artifacts are big and streamed.
- The **tracking server** is the HTTP layer in front of both stores; clients talk to it with a URI (`MLFLOW_TRACKING_URI`), so the same `mlflow.log_metric` call works on a laptop or a cluster.
- The **model registry** adds a lifecycle on top of runs: a registered model, numbered versions, aliases or stages (`Staging`, `Production`), and lineage back to the run that produced each version. This is how "the model from run 7a3f" becomes "the model serving traffic".
- Consequence for design: log small, structured things as metrics/tags (queryable) and big things as artifacts (cheap). Do not paste a 50 MB JSON blob into a metric.

### Source 3: https://docs.coreweave.com/products/wandb/ (runs, track/config, track/log, artifacts, sweeps, track/workspaces) — Weights & Biases
**URL:** https://docs.coreweave.com/products/wandb/runs.md
- "A run is a single unit of computation logged by Weights & Biases. You can think of a W&B Run as an atomic element of your whole project. In other words, each run is a record of a specific computation, such as training a model and logging the results, hyperparameter sweeps, and so forth."
- Each run carries a **config** (inputs), a **summary** (final values) and a **history** (per-step values). `wandb.init(config=...)` stores the config; `wandb.log({...}, step=...)` appends to the history.
- On config: "The `wandb.Run.config` property makes it easy to analyze your experiments and reproduce your work in the future." The config is a dictionary of hyperparameters, dataset names, model type and any other independent variable, and the UI can group and filter runs by it.
- "Data logged from your script is saved locally to your machine in a directory called `wandb`, then synced to the Weights & Biases cloud or your private server." Offline mode (`WANDB_MODE=offline`) writes the same files and syncs later.
- Artifacts: "Use W&B Artifacts to track and version data as the inputs and outputs of your W&B Runs." An artifact version has a digest and a lineage edge to the run that produced it, so a model can be traced back to the dataset it saw.
- **Sweeps** automate a search (grid, random, Bayesian) and run many agents against one config space; each trial is still a run, so the sweep is just a labelled group of runs.
- **Workspaces** are the comparison surface: a run table plus panels (line plots, parallel coordinates, scatter, bar), grouped by config values. The dashboard is downstream of the record; it adds no information the runs did not log.

### Source 4: https://sacred.readthedocs.io/en/stable/quickstart.html and https://hydra.cc/docs/intro/ and https://pip.pypa.io/en/stable/topics/repeatable-installs/ — configuration capture
**URL:** https://sacred.readthedocs.io/en/stable/quickstart.html
- Sacred wraps a function in an `Experiment` (`@ex.automain`), adds a CLI, and captures the run: source code, configuration, seed, host and environment. Config lives in `@ex.config` functions or ingredients, is overridable from the command line (`with optimizer.lr=0.01`), and observers (`MongoObserver`, `FileStorageObserver`) persist each run. The philosophy is "the experiment is a first-class object".
- Hydra composes hierarchical YAML configs from `conf/`: config groups (`conf/optimizer/sgd.yaml`), a defaults list, and overrides on the command line (`python train.py optimizer=sgd trainer.lr=0.01`). Multirun (`-m optimizer=sgd,adam`) is a sweep. Each run gets its own working directory with the fully resolved `config.yaml` and `.hydra/overrides.yaml` saved next to the outputs.
- The shared idea: **the configuration is data, not defaults buried in code**. The defaults file is not the record; the *resolved* config after overrides is. Log that, and log the overrides too.
- pip's repeatable-install note is the same problem one layer down: installing the same `requirements.txt` twice is not guaranteed to give the same environment, because a dependency range can resolve to a new version, and sdist builds can differ. Pin exact versions, ideally with hashes.

### Source 5: https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/005_visualization.html and https://www.tensorflow.org/tensorboard/hyperparameter_tuning_with_hparams and https://dvc.org/doc/start/experiments/experiment-tracking and .../comparing-experiments — search and run comparison
**URL:** https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/005_visualization.html
- Optuna: a **study** is the search, a **trial** is one evaluation. `trial.suggest_float/int/categorical` defines the space; a sampler (TPE by default) proposes; pruning stops hopeless trials early. `study.trials_dataframe()` turns the record into a table, and a storage URL (`sqlite:///optuna.db`) makes it shared and resumable.
- Its visualisations are the standard run-comparison toolkit: optimisation history (best value per trial), parallel coordinate (which parameter combinations win), slice and contour (one or two parameters against the objective), and parameter importance.
- TensorBoard **HParams** does the same inside TensorBoard: declare the space with `hp.hparams_config(hparams=..., metrics=[hp.Metric('accuracy')])`, log per-trial values with `hp.hparams(hparams)` and `hp.metric('accuracy', value)`, then use the HParams dashboard's table, parallel-coordinates and scatter views, with filtering by status.
- DVC experiments version the *data and pipeline* next to git: `dvc add` writes a `.dvc` pointer that git tracks, `dvc.yaml` declares stages with dependencies and outputs, and `dvc exp run` creates an experiment stored as a git ref (`refs/exps`) without polluting branches. `dvc exp show` compares them in one table, `dvc exp diff` shows what changed, and `dvc exp apply` or `dvc exp branch` promotes one.
- Across all three the pattern is the same: **persist every trial with its full config, then compare in a table or parallel-coordinates plot**. The optimiser is replaceable; the record is not.

### Source 6: https://docs.pytorch.org/docs/stable/notes/randomness.html and https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility and https://numpy.org/doc/stable/reference/random/generator.html and https://docs.python.org/3/library/random.html#notes-on-reproducibility and https://docs.python.org/3/using/cmdline.html#envvar-PYTHONHASHSEED and https://docs.jax.dev/en/latest/faq.html — reproducibility and randomness
**URL:** https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch states the limit plainly: "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds."
- What you can control: seed every generator (`torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy`, `random`); set `torch.backends.cudnn.deterministic = True` and `benchmark = False` (cuDNN otherwise benchmarks several kernels and picks the fastest, which varies run to run); set `torch.use_deterministic_algorithms(True)` to make PyTorch raise instead of silently using a nondeterministic kernel (a few ops have no deterministic implementation); and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` because cuBLAS needs a fixed workspace. "Deterministic operations are often slower than nondeterministic operations" is the price.
- DataLoader workers are a separate stream: with `num_workers > 0` each worker inherits a seeded base but interleaves batches; `worker_init_fn` and an explicit `generator` are the knobs. Reshuffling and non-deterministic parallel reads can change which sample lands in which batch even with a fixed global seed.
- cuBLAS: "By design, all cuBLAS API routines from a given toolkit version, generate the same bit-wise results at every run when executed on GPUs with the same architecture and the same number of SMs. However, bit-wise reproducibility is not guaranteed across toolkit versions because the implementation might differ due to some implementation changes." And: "This guarantee no longer holds when multiple CUDA streams are active or fixed-point emulation is used." The fix is one workspace per stream, one handle per stream, or `CUBLAS_WORKSPACE_CONFIG`.
- NumPy: "Generator does not provide a version compatibility guarantee. In particular, as better algorithms evolve the bit stream may change." A seed reproduces a stream only within a version. `SeedSequence` and `Generator.spawn` give independent child streams for parallel work; legacy `RandomState` is the frozen one.
- Python `random`: "Most of the random module's algorithms and seeding functions are subject to change across Python versions, but two aspects are guaranteed not to change: If a new seeding method is added, then a backward compatible seeder will be offered. The generator's random() method will continue to produce the same sequence when the compatible seeder is given the same seed."
- `PYTHONHASHSEED`: hash randomization for `str` and `bytes` is on by default, so set iteration order and anything that depends on hashing can differ between two runs of the same script. Set `PYTHONHASHSEED=0` when order matters.
- JAX takes the opposite design: there is no global generator. A key is an explicit value (`jax.random.PRNGKey(0)`), the same key gives the same numbers, and `jax.random.split` makes independent keys. Reproducibility is a consequence of passing state openly.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A seed reaches four generators (Python random, NumPy, PyTorch, DataLoader workers), but not the GPU kernel choice, stream order, library version or hardware, which are listed outside the seeded box.">
<defs><marker id="p144r2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="36" width="120" height="36" rx="6"/><text class="s" x="80" y="59" text-anchor="middle">seed = 0</text>
<path class="ln" d="M140,54 H160"/>
<path class="gr" d="M160,54 V196"/>
<path class="ln" d="M160,80 H186" marker-end="url(#p144r2)"/>
<path class="ln" d="M160,118 H186" marker-end="url(#p144r2)"/>
<path class="ln" d="M160,156 H186" marker-end="url(#p144r2)"/>
<path class="ln" d="M160,196 H186" marker-end="url(#p144r2)"/>
<rect class="bxo" x="190" y="64" width="145" height="30" rx="6"/><text class="s" x="262" y="84" text-anchor="middle">python random</text>
<rect class="bxo" x="190" y="102" width="145" height="30" rx="6"/><text class="s" x="262" y="122" text-anchor="middle">numpy</text>
<rect class="bxo" x="190" y="140" width="145" height="30" rx="6"/><text class="s" x="262" y="160" text-anchor="middle">torch</text>
<rect class="bxo" x="190" y="180" width="145" height="30" rx="6"/><text class="s" x="262" y="200" text-anchor="middle">data loader workers</text>
<rect class="bxw" x="20" y="228" width="300" height="52" rx="6"/>
<text class="s wa" x="32" y="248">seed does NOT fix:</text>
<text class="s" x="32" y="268">kernel choice · stream order · library version · hardware</text>
</svg>
<figcaption>A seed pins the pseudo-random streams; it does not pin the GPU kernels, execution order, library versions or hardware.</figcaption>
</figure>

### Source 7: https://docs.docker.com/build/building/best-practices/ and https://docs.docker.com/reference/dockerfile/ and https://pip.pypa.io/en/stable/topics/repeatable-installs/ — Docker for environment reproducibility
**URL:** https://docs.docker.com/build/building/best-practices/
- The image is the environment. "Image tags are mutable, meaning a publisher can update a tag to point to a new image." `FROM python:3.12` can silently become a different Python between two builds.
- "To fully secure your supply chain integrity, you can pin the image version to a specific digest. By pinning your images to a digest, you're guaranteed to always use the same image version, even if a publisher replaces the tag with a new image." So: `FROM python:3.12-slim@sha256:...`.
- Rebuild often with `--pull` and `--no-cache` to get security fixes; pin when you need the same bits. Those two goals conflict, so pin in the reproducible branch and refresh deliberately.
- Pin OS packages too (`apt-get install pkg=1.2.*`), combine `apt-get update` with the install in one `RUN` (cache busting), and keep build tools out of the runtime image with multi-stage builds.
- Pin Python packages with a lock file (pip-tools, `uv.lock`, `poetry.lock`) and ideally hashes; `requirements.txt` with ranges is not a lock. pip's own docs warn that a plain install is not repeatable.
- Record the built image digest in the run metadata (a tag is not enough). Then a run says exactly which bits it used.
- Secrets: `ENV` values persist in layers even if a later layer unsets them. Never bake tokens; mount at run time.

### Source 8: https://www.jmlr.org/papers/v22/20-303.html and https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf and https://www.acm.org/publications/policies/artifact-review-and-badging-current — reproducibility checklists
**URL:** https://www.jmlr.org/papers/v22/20-303.html
- Pineau et al. report on the NeurIPS 2019 reproducibility program: a code submission policy, a reproducibility checklist that authors complete, and a reproducibility challenge where volunteers re-ran papers. From the abstract: "Reproducibility, that is obtaining similar results as presented in a paper or talk, using the same code and data (when available), is a necessary step to verify the reliability of research findings."
- The ML Reproducibility Checklist v2.0 asks, in plain items: are dependencies listed? is training code available? is evaluation code available? are datasets described with source, splits and licence? are pretrained models identified? does the README give a results table with exact commands to reproduce each number? is the hyperparameter search space and method reported? how many runs, and are results reported as mean and variation? are runtime, energy and compute infrastructure reported?
- ACM artifact badging separates **Artifacts Available**, **Artifacts Evaluated** (Functional, Reusable) and **Results** (**Results Reproduced** = same artifacts, different team; **Results Replicated** = different artifacts). The definitions underneath are the repeatability / reproducibility / replicability trio from the section above.
- The checklist is a social technology: it makes the author state the claim and the evidence, and it makes the reviewer able to check it. It works because it is short, itemised and required.

### Source 9: https://arxiv.org/abs/1909.03004 and https://arxiv.org/abs/1909.06674 and https://arxiv.org/abs/2103.03098 and https://arxiv.org/abs/2207.07048 and Papers-with-Code releasing-research-code and Sculley et al. "Hidden Technical Debt" (NeurIPS 2015) — what actually breaks, and how to report it
**URL:** https://arxiv.org/abs/1909.03004
- Dodge et al., *Show Your Work*: a single test-set number hides the run-to-run spread. They argue for reporting the mean and standard deviation across seeds, and for "expected validation performance" as a function of the compute budget (a learning-curve view) instead of the single best checkpoint. Reporting cost: they quantify how many extra runs it takes.
- Raff, *A Step Toward Quantifying Independently Reproducible ML Research*: "We take the first step toward a quantifiable answer by manually attempting to implement 255 papers published from 1984 until 2017, recording features of each paper, and performing statistical analysis of the results. For each paper, we did not look at the authors code, if released, in order to prevent bias toward discrepancies between code ..." Code release helps, but it is neither necessary nor sufficient.
- Bouthillier et al., *Accounting for Variance in ML Benchmarks*: the reported score is one draw from a distribution with at least three major variance sources (data sampling, weight initialisation, hyperparameter choice), and benchmarks should report all of them. Accounting for variation can cut the compute needed for a reliable comparison dramatically (they report a factor around 51 on their setting). A benchmark is a distribution, not a point.
- Kapoor & Narayanan, *Leakage and the Reproducibility Crisis in ML-based Science*: "The use of ML methods for prediction and forecasting has become widespread across the quantitative sciences. However, there are many known methodological pitfalls, including data leakage, in ML-based science." They catalogue 17 fields and hundreds of papers (329 affected) where leakage inflated results, and the failures are not seed-level but design-level: the model saw information it would not have at prediction time.
- Sculley et al., *Hidden Technical Debt*: "Another potentially surprising area where debt can accumulate is in the configuration of machine learning systems." Configuration debt, glue code and the CACE principle ("Changing Anything Changes Everything") explain why a tracked config is not optional.
- Reading the five together: seeds and logs make a run repeatable; only a recorded config, data provenance, environment and a reported distribution make it reproducible; and only an independent implementation makes it replicable.

<figure class="dg">
<svg viewBox="0 0 500 260" role="img" aria-label="Three levels stacked: repeatable means same team, same setup, same artifacts; reproducible means different team, same artifacts; replicable means different team, different artifacts. The claim gets stronger going down.">
<defs><marker id="p144r3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The reproducibility ladder</text>
<rect class="bxo" x="20" y="40" width="140" height="40" rx="6"/><text class="s" x="90" y="65" text-anchor="middle">repeatable</text>
<text class="s" x="180" y="58">same team · same setup · same artifacts</text>
<text class="s m" x="180" y="74">run it twice on my machine</text>
<path class="ln" d="M90,80 V100" marker-end="url(#p144r3)"/>
<rect class="bxa" x="20" y="104" width="140" height="40" rx="6"/><text class="s" x="90" y="129" text-anchor="middle">reproducible</text>
<text class="s" x="180" y="122">different team · same artifacts</text>
<text class="s m" x="180" y="138">re-run the paper's code and data</text>
<path class="ln" d="M90,144 V164" marker-end="url(#p144r3)"/>
<rect class="bxw" x="20" y="168" width="140" height="40" rx="6"/><text class="s" x="90" y="193" text-anchor="middle">replicable</text>
<text class="s" x="180" y="186">different team · different artifacts</text>
<text class="s m" x="180" y="202">own implementation reaches the conclusion</text>
<text class="s m" x="20" y="238">each step down is a stronger claim, and harder to earn</text>
</svg>
<figcaption>The ladder from repeatable to reproducible to replicable; a seed only gets you the first rung.</figcaption>
</figure>

## The minimum record

If a run must be reproducible a year later, these are the fields that matter:

1. **Code** — git commit (and whether the tree was dirty).
2. **Config** — the fully resolved config after overrides, plus the overrides.
3. **Data** — dataset name, version or content hash, and the split.
4. **Environment** — image digest, Python and key library versions, CUDA/driver, GPU model.
5. **Seeds** — every generator (Python, NumPy, framework, DataLoader workers), and whether deterministic algorithms were on.
6. **Outputs** — metrics per step, final summary, artifacts (model, predictions), stdout.
7. **Repeats** — how many runs, and the mean and variation reported.
8. **The command** — the exact invocation that produced the run.

## The single fact

**Reproducibility is a property of the whole record, not of the seed: log the resolved config, the code commit, the data version, the environment digest and every seed, report the distribution over repeated runs, and pin the environment; a seed alone reproduces nothing.**

## Source list

1. `mlflow-tracking.md` — MLflow Tracking concepts, the Tracking API and autolog
2. `mlflow-architecture.md` — backend store vs artifact store, tracking server, model registry
3. `wandb-docs.md` — W&B runs, config, log, artifacts, sweeps, workspaces
4. `config-capture.md` — Sacred, Hydra and pip repeatable installs
5. `run-comparison.md` — Optuna visualisation, TensorBoard HParams, DVC experiments
6. `randomness.md` — PyTorch, cuBLAS, NumPy, Python `random`, `PYTHONHASHSEED`, JAX
7. `docker.md` — Docker build best practices and Dockerfile reference
8. `checklists.md` — Pineau et al. (JMLR 22(164)), ML Reproducibility Checklist v2.0, ACM artifact badging
9. `papers.md` — Dodge et al., Raff, Bouthillier et al., Kapoor & Narayanan, Papers with Code, Sculley et al.
