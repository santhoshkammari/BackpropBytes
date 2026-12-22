# 439 — The Notebook on a Laptop

**Part:** 12 MLOps > Why MLOps Exists — The Lifecycle and Its Debts > The Notebook on a Laptop
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every production ML story starts here: one data scientist, one laptop, one CSV, one notebook, one pickle, one small web app. It works. That is exactly the problem. The notebook is a great place to *find* a model and a bad place to *keep* one, and MLOps exists to cover the distance between the two.

Google's MLOps guidance names this starting point **Level 0**: "experimental code … interactively written and executed in notebooks by data scientists", with manual handoff between the data science and engineering steps, no CI/CD, and no performance monitoring of the deployed model (https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). The MLOps chapter of the book tells the same story as FraudShield v1: train in a cell, export `model.pkl`, hand it to an engineer, deploy, go home (`content/book/ch15/05-mlops.md`).

The rest of this report takes the notebook apart: what the file actually is, why the workflow works for exploration, the specific ways it leaks once the model is load-bearing, the debts that leak creates, and the smallest real steps out.

## Why it works: the notebook is a REPL with a save button

The notebook's strengths are real, and they are why it won:

- **Immediate feedback.** Run a cell, see a table or a plot, change one line, run again. For exploratory data analysis this loop is the fastest thing we have.
- **Literate output.** Code, prose, tables and charts live in one document, in the order you were thinking. That is a good report and a good teaching format.
- **Stateful convenience.** Load the 2 GB DataFrame once, keep poking at it in later cells without reloading.
- **Low ceremony.** No package layout, no `__main__`, no build step. Open it, type, go.

The same kernel keeps every object alive between cells, which is the convenience *and* the bug. A notebook session is a long-lived Python process with a global namespace that you mutate by hand, one cell at a time. The file records the text of the cells and the last outputs; it does not record the heap.

## What an `.ipynb` actually is

A notebook is JSON, defined by the `nbformat` schema. At the top level: `metadata`, `nbformat`, `nbformat_minor`, and `cells`. Each cell is `markdown` or `code`; a code cell carries `execution_count`, `outputs` and `metadata` (https://nbformat.readthedocs.io/en/latest/format_description.html).

Two consequences follow directly:

1. **The outputs are stored in the file.** They are the record of some past run, and nothing guarantees they match the current code. Editing a cell does not clear its output; you can scroll a notebook whose visible numbers were produced by code that no longer exists.
2. **`execution_count` is the only trace of order, and it is optional and can be skipped.** `In[7]` above `In[3]` is legal. The file has no notion of a "correct" order, and opening a fresh kernel does not replay the old one.

The kernel is a separate process. Restarting it throws away every variable, import and monkey-patch; deleting a cell does not. That is the whole hidden-state problem in one sentence: **the notebook is a document, the kernel is a program, and only the document is saved.**

## Where the laptop workflow breaks

### 1. Hidden state and false reproducibility

Out-of-order execution means the visible result depends on a sequence of runs that is not in the file. "It worked yesterday" is not a mystery; it is the expected behaviour of a system whose state is a process you closed.

The numbers from the largest study of real notebooks are grim. Pimentel et al. analysed 1.4 million notebooks from GitHub (1,159,166 after de-duplication) and found that among notebooks with an unambiguous execution order, **36.36% had cells executed out of order**, **76.90% had at least one execution-count skip**, only **24.11% executed successfully** without errors, and only **4.03%** produced the same results when re-executed (https://leomurta.github.io/papers/pimentel2019a.pdf). A notebook that runs is already rare; a notebook that reproduces is rarer still.

This is the oldest complaint about notebooks, and it predates the data: Joel Grus's 2018 "I don't like notebooks" talk is mostly about hidden state and out-of-order cells (https://www.youtube.com/watch?v=7jiPeIFXb6U). Rule et al.'s "Ten Simple Rules for Reproducible Research in Jupyter Notebooks" answers it with discipline: restart the kernel and run all cells, record dependencies, version everything, keep the notebook and its data together (https://arxiv.org/abs/1810.08055).

### 2. Environment drift

`!pip install xgboost` in a cell is not a dependency file. It is a wish. The next person's laptop resolves different versions (or the same package name from a different index), and a model can change without a line of your code changing.

Samuel and Mietchen tested this at scale on notebooks tied to biomedical publications: 27,271 notebooks from 2,660 repositories, 15,817 Python notebooks with declared dependencies, 10,388 environments that could be installed; only **1,203 ran without errors**, and of those **879 produced identical results while 324 produced different ones** (https://arxiv.org/abs/2308.07333). Even after the environment installs, roughly a quarter of the reproducible-looking runs disagree with the published output.

This is the problem reproducibility programs exist for. NeurIPS's reproducibility program found that code, data and environment disclosure were the bottleneck, and introduced a checklist that nearly every submission now fills in (Pineau et al., https://arxiv.org/abs/2003.12206). The lesson transfers directly: if the environment is not written down and pinned, the result is not a result.

### 3. Unversioned data

The data lives at `~/Downloads/churn_final_v2.csv`, or is re-pulled from a query in cell 3, with no hash and no snapshot. Rerun next week and the same code trains on different rows. Nothing errors; the numbers just move. Data is the axis teams skip when they version code, and it is the one that changes most often (see the "three moving parts" in `content/book/ch15/05-mlops.md`).

The human cost is documented as **data cascades**: compounding downstream failures that start with data issues. In interviews with 53 AI practitioners across India, East and West Africa and the USA, **92% reported at least one cascade** and **45.3% reported two or more** (Sambasivan et al., CHI 2021, https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518). Practitioners consistently described data work as undervalued relative to model work, which is exactly why the cascade keeps happening.

### 4. No tests, no CI

There is no test suite for a notebook's logic, and no machine checks it before it ships. In the Pimentel study only **1.54% of notebooks imported testing modules** at all (https://leomurta.github.io/papers/pimentel2019a.pdf). The ML Test Score rubric makes the gap concrete: 28 tests in four areas (data, model, ML infrastructure, monitoring) that a production ML system should pass, used to quantify production readiness and technical debt (Breck et al., https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/). A notebook passes almost none of them by construction.

### 5. Manual handoff and the bus factor

The usual deployment is: the data scientist pickles the model, sends it to an engineer, and the engineer re-implements the feature code in the serving path. Two copies of the same logic now exist, and they will diverge. This is **training-serving skew**: the model is trained on features built one way and asked to predict on features built another. It is a class of bug that no unit test on either side alone will catch.

Google's Level 0 description is blunt about the process being manual (https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), and the book gives the human version: the model is deployed by one person, and when that person leaves nobody knows how to retrain it (`content/book/ch15/05-mlops.md`). The pickle is not the model; the *ability to rebuild it* is the model.

### 6. Silent rot after launch

Once deployed, nothing watches it. The world moves, the input distribution moves, the upstream data pipeline changes a column, and the model keeps answering confidently. Sculley et al. call the resulting failures out by name: undeclared consumers, hidden feedback loops, and the CACE principle ("Changing Anything Changes Everything") in *Hidden Technical Debt in Machine Learning Systems* (https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). The earlier paper framed the economics: ML systems are the **high-interest credit card of technical debt**, because data dependencies make the debt hidden and fast-growing (https://research.google/pubs/machine-learning-the-high-interest-credit-card-of-technical-debt/).

### 7. Scaling and collaboration

One kernel serves one user. Two people cannot run the same notebook at once without stepping on each other; `.ipynb` diffs are JSON soup, so code review is weak; large outputs bloat the repo; and a training run that takes hours blocks the laptop. None of this is a correctness bug, and all of it is why the workflow stops working the moment the project becomes a team effort.

### 8. Security

A notebook is executable content with stored outputs. Jupyter's own security documentation is explicit that "the whole point of Jupyter is arbitrary code execution" and that notebook outputs can carry JavaScript/HTML that runs when a document is opened or rendered; untrusted notebooks must be treated as untrusted code, and the server itself must be protected with authentication because access to it means access to the machine (https://jupyter-notebook.readthedocs.io/en/master/security.html). The kernel also runs with the user's credentials, on the user's laptop, against the user's data. A shared notebook is a shared shell.

## The debts it creates

The pattern behind all eight failures is the same: *the system's true state is larger than the artifact that represents it.* The notebook represents code and outputs; the system also depends on the kernel, the packages, the data, the person, and the deployment glue. Every dependency that is not written down is debt.

Three framings are useful and complementary:

- **Technical debt** (Sculley et al.). The 2015 paper's famous picture puts "ML code" as a tiny box inside a huge system of configuration, data collection, feature extraction, serving infrastructure and monitoring. Its anti-patterns are exactly what a grown notebook becomes: glue code, pipeline jungles, dead experimental code paths, configuration debt, undeclared consumers, hidden feedback loops, entanglement.
- **Data cascades** (Sambasivan et al.). Data errors do not stay local; they compound downstream, and teams systematically under-invest in the data work that would stop them.
- **Oversight debt** (the argument of *It Comes in Notebooks*, https://arxiv.org/abs/2609.22903). When the record of what was run and why lives in scattered cells and stale outputs, reviewing or auditing the system becomes progressively harder, and the debt is paid by whoever has to answer for it later.

<figure class="dg">
<svg viewBox="0 0 420 310" role="img" aria-label="A notebook at the centre feeds a Flask app, a dashboard, a retrain cron job, a weekly report and a customer, none of which are declared inside it. Renaming a cell breaks them all.">
<defs><marker id="p439e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Everything that quietly depends on it</text>
<rect class="bx" x="20" y="38" width="150" height="40" rx="6"/>
<text x="95" y="63" text-anchor="middle">Flask app</text>
<rect class="bx" x="250" y="38" width="150" height="40" rx="6"/>
<text x="325" y="63" text-anchor="middle">dashboard</text>
<rect class="bxa" x="140" y="126" width="140" height="48" rx="6"/>
<text x="210" y="155" text-anchor="middle">the notebook</text>
<rect class="bx" x="8" y="140" width="112" height="40" rx="6"/>
<text x="64" y="165" text-anchor="middle">retrain cron</text>
<rect class="bx" x="300" y="140" width="112" height="40" rx="6"/>
<text x="356" y="165" text-anchor="middle">weekly report</text>
<rect class="bx" x="140" y="254" width="140" height="40" rx="6"/>
<text x="210" y="279" text-anchor="middle">a customer</text>
<path class="ln" d="M175,126 L115,82" marker-end="url(#p439e)"/>
<path class="ln" d="M245,126 L305,82" marker-end="url(#p439e)"/>
<path class="ln" d="M140,152 H124" marker-end="url(#p439e)"/>
<path class="ln" d="M280,152 H296" marker-end="url(#p439e)"/>
<path class="ln" d="M210,174 V250" marker-end="url(#p439e)"/>
</svg>
<figcaption>None of these consumers is declared in the notebook. Renaming one cell breaks all of them.</figcaption>
</figure>

A survey of real deployment case studies finds the same distribution of pain: data management, model engineering, deployment, monitoring, and organisational factors, with the non-model parts dominating (Paleyes et al., https://arxiv.org/abs/2011.09926). The notebook is not uniquely bad; it is just where all of this is still invisible.

## The path out

The MLOps maturity ladder is the standard map. Level 0 is manual notebooks; Level 1 automates the *training pipeline* (repeatable stages, experiment tracking, a model registry with staging → production promotion); Level 2 treats the *pipeline itself* as software, with CI/CD for pipeline code, data validation and model validation, plus continuous training (https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Recent surveys of MLOps maturity and tooling tell the same story with more vendors (https://arxiv.org/abs/2503.15577).

<figure class="dg">
<svg viewBox="0 0 420 272" role="img" aria-label="MLOps maturity has three levels. Level 0 is manual notebook work with handoff and no monitoring. Level 1 automates the training pipeline with tracking, a model registry and retraining. Level 2 treats the pipeline as software with CI/CD and continuous training.">
<defs><marker id="p439d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Each level automates one more thing</text>
<rect class="bxw" x="16" y="40" width="388" height="56" rx="6"/>
<text x="28" y="63">Level 0 - manual process</text>
<text class="s m" x="28" y="82">notebook, pickle, handoff, no monitoring</text>
<path class="ln" d="M210,96 V116" marker-end="url(#p439d)"/>
<rect class="bxa" x="16" y="120" width="388" height="56" rx="6"/>
<text x="28" y="143">Level 1 - ML pipeline automation</text>
<text class="s m" x="28" y="162">repeatable training, registry, retraining</text>
<path class="ln" d="M210,176 V196" marker-end="url(#p439d)"/>
<rect class="bxo" x="16" y="200" width="388" height="56" rx="6"/>
<text x="28" y="223">Level 2 - CI/CD pipeline automation</text>
<text class="s m" x="28" y="242">CI/CD for code, data and model, plus retraining</text>
</svg>
<figcaption>Level 0 is the laptop; each level turns one more manual step into something a machine repeats and a test can check.</figcaption>
</figure>

Concretely, from cheapest to most expensive:

1. **Restart and run all.** Before anything else, make the notebook run top-to-bottom in a fresh kernel. Strip outputs before committing (`nbstripout`), so the file contains code, not stale claims.
2. **Extract the cells into functions and modules.** The notebook becomes a thin driver over importable, testable code. This is the single biggest step: it turns hidden state into arguments and return values.
3. **Pin the environment.** A lockfile and, later, a container. "It worked on my laptop" becomes "it is the same image".
4. **Version the data and the model.** A hash or snapshot for every input (DVC, lakeFS, a query with a pinned date), and a registry entry for every artifact.
5. **Run headless with parameters.** `jupyter nbconvert --execute` or Papermill (`papermill in.ipynb out.ipynb -p month 2024-05`) executes the notebook from nothing, with tagged parameter cells, and saves the executed copy as evidence (https://papermill.readthedocs.io/en/stable/usage-parameterize.html).
6. **Add tests.** Start with data checks (schema, ranges, null rates), then model checks (a metric floor on a fixed holdout), then infrastructure and monitoring checks, roughly the ML Test Score areas.
7. **Track experiments and register models.** Params, metrics and artifacts in MLflow or equivalent, so runs are comparable and promotable.
8. **Automate the pipeline.** Data prep → features → train → evaluate as stages, triggered by a schedule or an event (Level 1).
9. **Add CI/CD and continuous training.** Test the pipeline code, validate the data, gate the model, deploy automatically, retrain on triggers (Level 2).
10. **Monitor in production.** Drift, latency, errors, and eventually outcomes; alerts that page a human; a rollback path.

Not every step is needed on day one. The first three remove most of the reproducibility failures, and they cost an afternoon.

## When the notebook remains the right tool

Exploration, EDA, visual debugging, prototyping an idea, teaching, one-off analyses, and report generation (executed, so the numbers are real). The rule is not "never notebooks"; it is **notebooks for finding the model, code for keeping it**. A notebook is a fine front-end as long as the thing it calls is also runnable without it.

## Related material in this repo

- Long read: `content/book/ch15/05-mlops.md` (The Notebook on a Laptop, Why Models Rot, From Notebook to Pipeline, CI/CD for ML, maturity levels).
- Companion notes: `content/book/ch15/09-nice-to-know.md` (ML technical debt, data cascades, feedback loops).
- Next topics in this section: 440 Why Models Rot, 441 From Notebook to Pipeline, 442 The Full Lifecycle, 443 MLOps Maturity Levels, 444 ML Technical Debt.
