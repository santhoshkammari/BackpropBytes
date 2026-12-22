# 449 — Orchestration lineage: cron → Airflow → asset-centric

**Part:** 12 MLOps > Data Foundations > Orchestration lineage: cron → Airflow → asset-centric
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The question: who tells the pipes when to run?

A data or ML pipeline is a set of steps with an order: ingest orders, compute
features, validate them, train, evaluate, publish. Storage and movement tools do
the steps. Something still has to decide *when* a step runs, *whether* its inputs
are ready, *what* happens when it fails, and *which* historical periods need to be
recomputed. That job is **orchestration**.

An orchestrator is not a compute engine. It is a control plane: a scheduler, a
dependency graph, a state store, a retry policy, a UI/API, and an audit trail. The
work itself runs in workers, containers, clusters, or plain shell commands.

The lineage in this topic is really a change in the *unit of thought*:

1. **Time** (cron): run this command at this minute.
2. **Tasks** (Airflow, Luigi, Oozie): run this task after those tasks succeed.
3. **Assets** (Dagster, newer Airflow, ML artifact systems): make this dataset,
   model or report exist; the orchestrator works out which tasks to run.

Each step fixes a limitation of the one before, and each keeps the earlier one
underneath. Airflow still has cron-like timetables. Dagster still runs ops and
jobs. Asset-centric systems did not delete task graphs; they put a data-aware
layer above them.

## Orchestration and frameworks: what the tool actually does

Across the frameworks, the recurring responsibilities are:

- **Scheduling**: time-based (cron), event-based (a file or table changed), or
  manual/API-triggered.
- **Dependency resolution**: do not start a task until its upstreams are in the
  right state; skip or fail downstream work when they are not.
- **State and history**: record every run, attempt, log and output so a human can
  answer "what ran, when, on which data, and did it work?"
- **Retries and failure handling**: retry transient failures, alert on terminal
  ones, and avoid two copies of the same run overlapping.
- **Backfills**: replay a historical range with the same code, one run per
  interval.
- **Resource control**: concurrency limits, pools, queues, executors, GPU or
  Kubernetes resources.
- **Lineage and data awareness**: know which task produced which table/model and
  trigger consumers when it changes.

Frameworks differ on which of these is the *primary abstraction*. Airflow's is
the DAG of tasks. Prefect's is the Python flow. Dagster's is the asset. ML
frameworks such as Kubeflow Pipelines, Flyte and Metaflow add typed artifacts,
caching and per-step resources on top.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Three generations. Cron: one clock fires three independent scripts with no edges between them. Task DAG: ingest, features and train are boxes connected by dependency arrows, with a retry arrow back to features. Asset graph: orders, features and model are data assets, and the orchestrator chooses tasks to materialize the requested asset.">
<defs><marker id="t449a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="78" y="22" text-anchor="middle">cron</text>
<text class="h" x="240" y="22" text-anchor="middle">task DAG</text>
<text class="h" x="402" y="22" text-anchor="middle">asset graph</text>
<line class="gr" x1="158" y1="8" x2="158" y2="258"/>
<line class="gr" x1="320" y1="8" x2="320" y2="258"/>
<circle class="fa" cx="78" cy="48" r="16"/>
<text class="s" x="78" y="53" text-anchor="middle">clock</text>
<path class="ln" d="M78,64 V82 M78,82 H40 V96 M78,82 H78 V96 M78,82 H116 V96" marker-end="url(#t449a)"/>
<rect class="bx" x="12" y="98" width="56" height="28" rx="4"/><text class="s" x="40" y="117" text-anchor="middle">job A</text>
<rect class="bx" x="72" y="98" width="56" height="28" rx="4"/><text class="s" x="100" y="117" text-anchor="middle">job B</text>
<rect class="bx" x="132" y="98" width="56" height="28" rx="4"/><text class="s" x="160" y="117" text-anchor="middle">job C</text>
<text class="s m" x="78" y="150" text-anchor="middle">each line independent</text>
<text class="s m" x="78" y="170" text-anchor="middle">no edges, no retry,</text>
<text class="s m" x="78" y="190" text-anchor="middle">no backfill, no state</text>
<text class="s wa" x="78" y="216" text-anchor="middle">timer, not</text>
<text class="s wa" x="78" y="234" text-anchor="middle">orchestrator</text>
<rect class="bx" x="172" y="42" width="64" height="26" rx="4"/><text class="s" x="204" y="59" text-anchor="middle">ingest</text>
<rect class="bx" x="172" y="92" width="64" height="26" rx="4"/><text class="s" x="204" y="109" text-anchor="middle">features</text>
<rect class="bx" x="172" y="142" width="64" height="26" rx="4"/><text class="s" x="204" y="159" text-anchor="middle">train</text>
<path class="ln" d="M204,68 V92" marker-end="url(#t449a)"/>
<path class="ln" d="M204,118 V142" marker-end="url(#t449a)"/>
<path class="la dash" d="M244,105 C272,105 272,60 240,55" marker-end="url(#t449a)"/>
<text class="s ac" x="282" y="82" text-anchor="middle">retry</text>
<text class="s m" x="240" y="196" text-anchor="middle">scheduler + state DB</text>
<text class="s m" x="240" y="216" text-anchor="middle">dependencies decide</text>
<text class="s m" x="240" y="236" text-anchor="middle">what runs; backfill</text>
<text class="s m" x="240" y="254" text-anchor="middle">replays old intervals</text>
<rect class="bxa" x="342" y="42" width="54" height="26" rx="4"/><text class="s" x="369" y="59" text-anchor="middle">orders</text>
<rect class="bxa" x="342" y="92" width="54" height="26" rx="4"/><text class="s" x="369" y="109" text-anchor="middle">features</text>
<rect class="bxa" x="342" y="142" width="54" height="26" rx="4"/><text class="s" x="369" y="159" text-anchor="middle">model</text>
<path class="ln" d="M369,68 V92 M369,118 V142"/>
<text class="s m" x="402" y="84">lineage</text>
<text class="s m" x="402" y="134">lineage</text>
<rect class="bx" x="330" y="196" width="78" height="30" rx="4"/><text class="s" x="369" y="215" text-anchor="middle">materialize</text>
<path class="la" d="M369,196 V172" marker-end="url(#t449a)"/>
<text class="s m" x="402" y="242" text-anchor="middle">"make model</text>
<text class="s m" x="402" y="258" text-anchor="middle">exist"</text>
</svg>
<figcaption>The unit of thought moves from a clock, to a graph of tasks, to a graph of data assets.</figcaption>
</figure>

## cron + shell scripts: time-based triggers, no dependencies, retries or backfills

### Where cron came from

cron is a Unix daemon that wakes every minute and runs commands whose five time
fields (minute, hour, day of month, month, day of week) match the clock. It first
appears in Sixth Edition Unix in May 1975 and was standardised in Version 7 Unix
in 1979, where it read a single system table at `/usr/lib/crontab` and matched it
every minute (CronRadar's sourced history:
https://cronradar.com/blog/history-of-cron; the V7 manual page:
https://www.unix.com/man_page/v7/8/cron/). The V7 source is public in the Unix
Heritage Society archive:
https://www.tuhs.org/cgi-bin/utree.pl?file=V7%2Fusr%2Fsrc%2Fcmd%2Fcron.c.
Per-user crontabs, `crontab` and the mail-the-output behaviour came later; the
crontab format was frozen by POSIX and the implementation most Linux systems run
descends from Paul Vixie's 1987 cron (https://cronradar.com/blog/history-of-cron).

Modern `crontab(5)` states the contract plainly: "cron(8) examines cron entries
every minute" (https://man7.org/linux/man-pages/man5/crontab.5.html). That
sentence contains both cron's strength and its limit. It is a stateless clock
matcher.

### What cron gives you

```bash
# BiteBridge, 2015: the whole pipeline in one crontab
# m h dom mon dow  command
0 2 * * *  cd /srv/bitebrige && ./nightly.sh >> /var/log/bitebrige.log 2>&1
```

- A time trigger, on every Unix box, with no service to build.
- A user context and a shell.
- Mail of stdout/stderr when `MAILTO` is set (crontab(5)).
- The simplest possible mental model, which is why it is still the entry point
  and still inside Kubernetes CronJobs and systemd timers.

### What cron does not give you

- **Dependencies.** Each crontab line is independent. If the 2:00 ingest and the
  2:30 feature job are separate lines, the feature job runs at 2:30 whether or
  not ingest succeeded. You can chain inside one shell line with `&&`, but that
  only orders commands within that one invocation; it gives no graph, no
  cross-run state and no visibility.
- **Retries.** A non-zero exit is recorded nowhere useful. There is no retry
  policy, no backoff, no dead-letter. The job is simply gone until tomorrow.
- **Catch-up / backfill.** A minute that passed while the machine was off or the
  daemon was stopped is never looked at again. That is why anacron exists: it
  "does not assume that the machine is running continuously" and runs a daily,
  weekly or monthly job if its period has elapsed (anacron(8):
  https://www.man7.org/linux/man-pages/man8/anacron.8.html). Even anacron runs a
  missed job **once**, not once per missed period, and it only understands days
  (CronRadar on anacron catch-up:
  https://cronradar.com/learn/systems/anacron/catch-up). systemd timers behave
  the same way unless `Persistent=true`, and even then they run the service once,
  not a backlog (https://vivere.dev/answers/catch-up-missed-scheduled-run).
- **State and history.** There is no record of success or failure beyond logs
  and mail, so silence means both "healthy" and "never ran" (Cleo's Blog:
  https://cleosnine.com/writing/scheduled-jobs-that-survive.html).
- **Alerting, concurrency control, and data awareness.** Two copies can overlap;
  a slow run can collide with the next. Nothing knows that a table changed.

### The shell script is the real 2015 orchestrator

Teams did not use bare cron; they used cron plus a shell script that encoded the
DAG by hand:

```bash
#!/usr/bin/env bash
set -euo pipefail
exec 9>/var/lock/bitebrige.lock && flock -n 9 || exit 0   # no overlap
cd /srv/bitebrige
./extract.sh "$(date +%F)"
./transform.sh "$(date +%F)"
./validate.sh "$(date +%F)"      # exits non-zero on bad data
./train.sh "$(date +%F)"
```

This is a real improvement: `set -e` stops the chain, `flock` prevents overlap,
exit codes propagate, and the log has an order. But the script is still a single
opaque task to cron. If `transform` fails at step 2 of 4, you rerun the whole
thing, and the retry redoes `extract` too. There is no per-step state, no partial
retry, no UI, no backfill of a date range, and no way to ask which dates succeeded.
Error handling is whatever the author remembered to write, in every script,
forever.

That is the gap Airflow was created to fill.

## Airflow: the task-DAG era

### History

Airflow was started in October 2014 by Maxime Beauchemin at Airbnb, was open
source from the first commit, and was announced publicly in June 2015. It joined
the Apache Incubator in March 2016 and became a Top-Level Project in January
2019 (Airflow project page:
https://airflow.apache.org/docs/apache-airflow/stable/project.html; ASF
announcement:
https://news.apache.org/foundation/entry/the-apache-software-foundation-announces44).
It did not invent DAG workflows: Yahoo's Oozie (2010), Spotify's Luigi (2012)
and LinkedIn's Azkaban (2014) came first (Prefect's history:
https://www.prefect.io/blog/brief-history-of-workflow-orchestration; Luigi's
2012 announcement: https://erikbern.com/2012/10/21/luigi-build-complex-pipelines-of-tasks.html).
Airflow's advantage was a Python-defined DAG, a scheduler, a rich operator
ecosystem and a usable web UI, all open source.

Airflow 2.0 (17 December 2020) added the TaskFlow API, a fully specified REST
API, and a highly available scheduler (Airflow 2.0 announcement:
https://airflow.apache.org/blog/airflow-two-point-oh-is-here/). Airflow 3.0
arrived on 22 April 2025 and is covered in the next section.

### How a DAG is actually implemented

Airflow's model, from the official docs
(https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html):

- A **DAG** is a Python object holding a schedule, tasks, dependencies,
  callbacks and defaults. It is written in a `.py` file and parsed by the DAG
  processor.
- A **task** is a node: an Operator (a prebuilt unit such as `BashOperator`), a
  Sensor (wait for something), or a `@task`-decorated Python function
  (TaskFlow).
- **Dependencies** are edges, written `a >> b` or `a.set_downstream(b)`. By
  default a task runs only when all upstreams succeeded; `trigger_rule`
  changes that (for example `all_done` for cleanup).
- A **DAG run** is one instantiation of the DAG for a logical date or data
  interval. A **task instance** is one task in one run, with its own state,
  try number and logs (https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dag-run.html).
- **Scheduling** is time-based (cron or a timetable), asset-based, or manual.
  `catchup=True` makes the scheduler create runs for every interval since
  `start_date`; `catchup=False` (the Airflow 3 default) only schedules the most
  recent interval. A **backfill** is the explicit command to create runs for a
  chosen historical window (https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/backfill.html).

The execution components in Airflow 3 are the **scheduler** (decides what is
ready and sends it to the executor), the **DAG processor** (parses files and
serialises them into the metadata database), the **API server** (REST plus UI,
and the endpoint tasks talk to), the **metadata database** (Postgres/MySQL:
run and task state, variables, XComs), **workers**, and the optional
**triggerer** for deferred tasks
(https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html).
The separation matters: a task never talks to the metadata database directly in
Airflow 3; it talks to the API server through the Task SDK.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Airflow 3 components. DAG files are parsed by the DAG processor into the metadata database. The scheduler reads the metadata database and sends ready tasks through the executor to workers. A worker runs the task in a subprocess using the Task SDK, which calls the API server. The API server serves the UI and REST clients and writes state to the metadata database.">
<defs><marker id="t449b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Airflow 3: who talks to whom</text>
<rect class="bx" x="20" y="40" width="84" height="30" rx="4"/><text class="s" x="62" y="59" text-anchor="middle">DAG files</text>
<path class="ln" d="M104,55 H126" marker-end="url(#t449b)"/>
<rect class="bxa" x="128" y="40" width="96" height="30" rx="4"/><text class="s" x="176" y="59" text-anchor="middle">DAG processor</text>
<path class="ln" d="M224,55 H262" marker-end="url(#t449b)"/>
<rect class="bxo" x="264" y="40" width="96" height="30" rx="4"/><text class="s" x="312" y="59" text-anchor="middle">metadata DB</text>
<path class="ln" d="M312,70 V100" marker-end="url(#t449b)"/>
<rect class="bxa" x="250" y="102" width="124" height="30" rx="4"/><text class="s" x="312" y="121" text-anchor="middle">scheduler</text>
<path class="ln" d="M250,117 H196" marker-end="url(#t449b)"/>
<rect class="bx" x="106" y="102" width="88" height="30" rx="4"/><text class="s" x="150" y="121" text-anchor="middle">executor</text>
<path class="ln" d="M150,132 V160" marker-end="url(#t449b)"/>
<rect class="bx" x="106" y="162" width="88" height="30" rx="4"/><text class="s" x="150" y="181" text-anchor="middle">worker</text>
<path class="ln" d="M150,192 V220" marker-end="url(#t449b)"/>
<rect class="bx" x="102" y="222" width="96" height="30" rx="4"/><text class="s" x="150" y="241" text-anchor="middle">task subprocess</text>
<path class="la" d="M198,237 H238" marker-end="url(#t449b)"/>
<rect class="bxa" x="240" y="222" width="100" height="30" rx="4"/><text class="s" x="290" y="241" text-anchor="middle">Task SDK</text>
<path class="la" d="M340,237 H366" marker-end="url(#t449b)"/>
<rect class="bxa" x="368" y="222" width="96" height="30" rx="4"/><text class="s" x="416" y="241" text-anchor="middle">API server</text>
<path class="ln" d="M416,222 V70" marker-end="url(#t449b)"/>
<text class="s m" x="404" y="150" text-anchor="end">state, XCom,</text>
<text class="s m" x="404" y="166" text-anchor="end">logs via REST</text>
<rect class="bx" x="384" y="102" width="80" height="30" rx="4"/><text class="s" x="424" y="121" text-anchor="middle">UI / REST</text>
<path class="ln" d="M424,132 V222" marker-end="url(#t449b)"/>
<text class="s m" x="14" y="284">A worker never touches the metadata DB directly:</text>
<text class="s m" x="14" y="298">it runs the task and the Task SDK calls the API server.</text>
</svg>
<figcaption>The scheduler owns decisions and state; workers only execute, and the Task SDK is the narrow contract between them.</figcaption>
</figure>

### A small DAG, with the parts that matter

```python
# dags/bitebrige_daily.py  (Airflow 3 style)
from datetime import datetime, timedelta
from airflow.sdk import dag, task

@dag(schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False,
     default_args={"retries": 2, "retry_delay": timedelta(minutes=5)})
def bitebrige_daily():
    @task
    def extract(ds: str) -> str:
        return pull_orders(ds)                  # ds = logical date

    @task
    def features(raw: str, ds: str) -> str:
        return build_features(raw, ds)

    @task
    def validate(path: str) -> None:
        check_row_counts(path)                  # raises -> downstream skipped

    @task
    def train(path: str, ds: str) -> str:
        return train_model(path, ds)

    raw = extract("{{ ds }}")
    feats = features(raw, "{{ ds }}")
    validate(feats) >> train(feats, "{{ ds }}")

bitebrige_daily()
```

The important parts are not the syntax:

- `retries=2` re-runs the **whole task**, not the line that failed. That is only
  safe if the task is idempotent (next section).
- `catchup=False` means a new DAG does not explode into years of runs. Turn it
  on when every interval must exist, and use a backfill when you want a specific
  window.
- Passing `{{ ds }}` (the logical date) instead of `datetime.now()` is what makes
  a rerun of an old interval target the same partition. Airflow's best-practice
  page says this directly, and recommends UPSERT over INSERT and reading a
  specific partition rather than "latest"
  (https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html).
- Failure of `validate` marks downstream tasks `upstream_failed`; they do not
  run on half-validated data.

XCom is how small values move between tasks: a key, the producing task and DAG,
and a JSON-serialisable value stored in the metadata database. It is explicitly
"only designed for small amounts of data"; dataframes and model weights belong
in object storage, with a path passed through XCom
(https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/xcoms.html).
XComs are cleared when a task retries, so they cannot be used to carry state
across attempts.

### Strengths and the ML-shaped cracks

What Airflow got right: a declarative Python DAG, a scheduler with a state
database, a huge provider ecosystem, a UI that shows every run, and an
operational model that scales from a laptop to a cluster. Those are why it
became the reference implementation of "orchestrator".

What hurt ML teams: DAGs are written for fixed task graphs, so data-dependent
fan-out was awkward (dynamic task mapping came later); XCom is not an artifact
store; testing a DAG means constructing a DAG-run context; and the pipeline
knows tasks, not the datasets they produce. Those gaps are exactly what the
next generation attacked.

## Airflow 3 (2025): DAG versioning, Task SDK, assets

Airflow 3.0.0 was released on 22 April 2025
(https://airflow.apache.org/blog/airflow-three-point-oh-is-here/; release notes:
https://github.com/apache/airflow/releases/tag/3.0.0). The headline changes:

- **DAG versioning** (AIP-65 and AIP-66, via DAG bundles). A DAG run finishes
  on the version it started with, even if new code is uploaded mid-run. The UI
  can show the task structure, code, logs and history for the version that
  actually ran. Before this, editing a DAG file could change the meaning of runs
  already in progress, which made "what exactly ran last Tuesday?" hard to
  answer.
- **Task SDK and Task Execution Interface** (AIP-72). DAG authoring moves to a
  stable `airflow.sdk` namespace, and tasks run in a client-server architecture:
  workers call the API server instead of opening the metadata database. The
  docs describe it as a "lightweight runtime environment for running Airflow
  tasks in external systems such as containers, edge environments, or other
  runtimes", with language-agnostic execution as the goal
  (https://airflow.apache.org/docs/task-sdk/stable/). The first non-Python SDK
  was planned for Go.
- **Assets** (AIP-74/AIP-75). The Dataset concept introduced in Airflow 2.4
  (September 2022) was renamed and extended to Asset, with a `@asset` decorator,
  watchers, and event-driven scheduling from external systems (AIP-82; AWS SQS
  was the first integration). Datasets were always "data-aware scheduling"
  (https://airflow.apache.org/blog/airflow-2.4.0/); Assets make the same idea
  first-class and connect it to the UI and lineage.
- **Architecture and UX**: a new React UI on FastAPI (AIP-38/AIP-84), an Edge
  Executor for remote/edge workers (AIP-69), scheduler-managed backfills with UI
  support (AIP-78), and support for non-data-interval DAGs used by inference and
  hyperparameter runs (AIP-83).

The docs are explicit about breaking changes: `schedule=None` and
`catchup=False` are now defaults, `schedule_interval` and `timetable` are gone in
favour of `schedule`, and direct metadata-database access from task code is no
longer supported (release notes above; upgrade guide
https://airflow.apache.org/docs/apache-airflow/stable/installation/upgrading_to_airflow3.html).

The honest reading: Airflow 3 did not become Dagster. It is still a task-first
orchestrator with a DAG as the unit of authoring. But it now records versions,
separates execution from the control plane, and understands data assets as
scheduling inputs, which removes most of the "Airflow is not data-aware" critique
that motivated its rivals.

## Still the default orchestrator

The numbers consistently put Airflow first, even as alternatives grow:

- The State of Production ML 2024 survey (177 self-selected practitioners) had
  Airflow at 41% of workflow-orchestrator answers, in-house systems second at
  17%, Argo Workflows at 11%, Prefect 5% and Dagster 1%
  (https://ethical.institute/reports/state-of-ml-2024/).
- DataTalks.Club's 2025 survey of 200+ data professionals had Airflow at 48.3%,
  AWS Step Functions 12%, Mage 7.2%, Prefect 6.7%, Dagster 4.8%
  (https://datatalks.club/blog/how-do-data-professionals-use-data-engineering-tools-and-practices.html).
- Astronomer's State of Airflow 2025, built from 5,255 survey responses, reports
  31M+ monthly downloads in November 2024 (up from under 900K in 2020) and 77K+
  organisations using Airflow
  (https://www.astronomer.io/press-releases/astronomer-releases-2025-state-of-airflow-report/).
- The follow-up 2025 number cited by practitioners shows Airflow still first but
  down to about 32%, with Databricks rising; surveys are self-selected, so treat
  the exact shares as directional.

The CNCF Technology Radar for ML orchestration (October 2025) put Airflow and
Metaflow in "adopt", with Airflow the most recommended and highest-usefulness
tool (https://www.cncf.io/wp-content/uploads/2025/11/cncf_report_techradar_111025a.pdf).
"Default" here means default for scheduled batch data work, not default for every
ML job.

## Dagster (2019) and Prefect (2018): asset-centric and plain-Python alternatives

### Prefect: orchestrate the Python you already wrote

Prefect was founded in 2018 by Jeremiah Lowin, a former Airflow PMC member, and
open-sourced in March 2019 (the 2018 origin post:
https://medium.com/the-prefect-blog/positive-and-negative-data-engineering-a02cb497583d;
the open-source announcement:
https://medium.com/the-prefect-blog/prefect-is-open-source-744e3c00cf35). Its
founding idea is **negative engineering**: most data engineering time goes to
defensive work (what if the data is malformed, the machine dies, the code
succeeds but the report of success is lost), so an orchestrator should handle
that without forcing you to rewrite your code around its abstractions.

Prefect's API is a decorator on ordinary Python: `@flow` and `@task`. Its
first generation still built a DAG behind the scenes. Prefect 2.0 (July 2022)
removed the requirement that workflows be DAGs, letting native Python control
flow (if/else, loops, dynamically created tasks) drive execution
(https://www.prefect.io/blog/prefect-global-coordination-plane; the docs'
mini-history: https://www.prefect.io/docs/v3/get-started). Prefect 3.0
(September 2024) added transactional semantics, an open-source events and
automations engine, and large performance gains
(https://www.prefect.io/blog/introducing-prefect-3-0). The task title's
"(2018)" is the founding year; the open-source release is 2019.

### Dagster: define the data, not the tasks

Dagster was founded in 2018 by Nick Schrock (a GraphQL co-creator who left
Facebook in 2017), with the public rollout in mid-2019 and Dagster 1.0 in August
2022 (Nick's account: https://www.contributor.fyi/dagster; the 1.0 post:
https://dagster.io/blog/dagster-1-0-hello). The task title's "(2019)" refers to
that public open-source launch.

Dagster's distinctive abstraction is the **software-defined asset** (SDA): a
declarative Python object that names a data product (a table, file, ML model or
report), describes its upstream dependencies, and wraps the function that
computes it. The function's argument names imply the dependency edges
(https://docs.dagster.io/guides/build/assets/defining-assets). The orchestrator
then reconciles the desired asset graph with what has actually been
materialised, and runs only what is needed to produce the requested asset.

The SDA API was experimental in Dagster 0.12.12 (2021), broadened in 0.14.0 in
February 2022 (Nick's announcement:
https://dagster.io/blog/rebundling-the-data-platform), and stable by 1.0. The
lineage is explicit: instead of "run these ops and record what they happened to
produce", you say "this table should exist, computed from that table" and let the
orchestrator derive the execution graph. Assets have partitions (time, static,
dynamic, multi-dimensional), materialisation history, lineage and freshness
policies (https://docs.dagster.io/guides/build/partitions-and-backfills/partitioning-assets).

### Why asset-centric won mindshare for ML

An ML pipeline's real outputs are artifacts: a feature table, a training set, a
model version, an evaluation report. The task graph is an implementation detail.
Describing the artifacts makes it natural to:

- skip work whose inputs have not changed (nothing to recompute if the asset is
  already materialised for that partition);
- answer "which model came from which data?" by walking lineage;
- backfill one partition of one asset without rerunning unrelated tasks;
- attach checks, owners and freshness expectations to the thing people care
  about.

The trade-off is conceptual weight: Dagster has assets, ops, jobs, schedules and
sensors, and the asset layer is a big idea to learn. Prefect is lighter and more
imperative. Airflow has the largest ecosystem and is often already installed.
None of the three is a wrong answer; the choice is mostly about which
abstraction your team will actually maintain.

## Retries and idempotency

Retries are the feature that makes an orchestrator worth having, and the feature
that most often corrupts data when misunderstood.

**Idempotent** means an operation produces the same final state whether it runs
once or many times. AWS's Well-Architected guidance puts it well: distributed
systems offer at-most-once or at-least-once delivery, "providing an exactly-once
effect is much harder", and the practical answer is an idempotency token that
the receiver deduplicates
(https://docs.aws.amazon.com/wellarchitected/latest/framework/rel04-bp04.html).
Kafka's documentation makes the same three-way distinction
(at-most-once, at-least-once, exactly-once) and notes that its exactly-once
guarantee is scoped to Kafka transactions
(https://docs.confluent.io/kafka/design/delivery-semantics.html). A common
engineering summary is: at-least-once transport + idempotent processing +
explicit state transitions + reconciliation. Exactly-once is a property of a
bounded system, not of a network
(https://narcismiclaus.com/programming/architecture/16-delivery-semantics/).

**A retry repeats the whole task.** Airflow's docs say tasks should "produce
the same outcome on every re-run", warn that an `INSERT` can duplicate rows and
recommend `UPSERT`, and warn that `datetime.now()` gives a different result on
each attempt (https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html).
Astronomer's guidance adds that retries protect against killed containers and
zombie processes, but "if your task starts a process in an external system, a
retry can result in running the process twice"
(https://www.astronomer.io/docs/airflow/dag-best-practices).

The safe patterns are boring and effective:

- **Partition overwrite**: derive the partition key from the logical date
  (`{{ ds }}`), and replace that partition inside one transaction
  (`DELETE WHERE ds = :ds; INSERT ...`). A retry rewrites the same rows.
- **Upsert / MERGE** on a natural key, with a uniqueness constraint in the
  database.
- **Idempotency keys** for external side effects (payments, emails, API calls):
  pass the same key on every retry and let the receiver deduplicate.
- **Write to a temp location, then atomically rename/commit** so consumers never
  see a half-written output.
- **Content-addressed or versioned outputs** so a rerun of the same input
  produces the same artifact name instead of a new one.

The anti-patterns are equally consistent: appending without a key, using wall
clock time or random IDs in paths, mutating shared state before the task
succeeds, and retrying a non-idempotent side effect.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Two retry strategies for a daily partition. Overwrite: attempt 1 writes 3 rows for 2026-01-01, attempt 2 replaces the same partition, final count 3. Append: attempt 1 writes 3 rows, attempt 2 adds 3 more, final count 6 with duplicates.">
<defs><marker id="t449c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Same retry, two write strategies</text>
<text class="s m" x="14" y="48">partition key = logical date = 2026-01-01</text>
<text class="s" x="14" y="80">overwrite</text>
<rect class="bxo" x="96" y="62" width="150" height="30" rx="4"/><text class="s" x="171" y="81" text-anchor="middle">attempt 1: 3 rows</text>
<path class="la" d="M246,77 H282" marker-end="url(#t449c)"/>
<rect class="bxo" x="284" y="62" width="150" height="30" rx="4"/><text class="s" x="359" y="81" text-anchor="middle">attempt 2: replace</text>
<text class="s ok" x="96" y="110">final: 3 rows</text>
<text class="s m" x="284" y="110">DELETE ds, INSERT ds, commit</text>
<text class="s" x="14" y="160">append</text>
<rect class="bxw" x="96" y="142" width="150" height="30" rx="4"/><text class="s" x="171" y="161" text-anchor="middle">attempt 1: 3 rows</text>
<path class="lw" d="M246,157 H282" marker-end="url(#t449c)"/>
<rect class="bxw" x="284" y="142" width="150" height="30" rx="4"/><text class="s" x="359" y="161" text-anchor="middle">attempt 2: +3 rows</text>
<text class="s wa" x="96" y="190">final: 6 rows, 3 duplicated</text>
<text class="s m" x="284" y="190">INSERT only</text>
<line class="gr" x1="14" y1="212" x2="466" y2="212"/>
<text class="s m" x="14" y="236">A retry is safe only when the write is keyed:</text>
<text class="s m" x="14" y="254">same partition, same idempotency key, same result.</text>
<text class="s m" x="14" y="272">Otherwise the orchestrator happily doubles your data.</text>
</svg>
<figcaption>A retry is not a recovery if it appends: the partition key is what makes a second attempt harmless.</figcaption>
</figure>

Two more practical points:

- **Retry budgets, not infinite retries.** Set max attempts, backoff with
  jitter, and a total time budget; retrying a saturated dependency makes an
  outage worse. Distinguish retryable (timeout, 5xx, transient network) from
  terminal (bad input, validation failure) errors. Airflow 3.3 added per-exception
  retry policies for exactly this.
- **Backfills are retries of history.** A backfill re-runs old intervals, so it
  needs the same idempotency. Airflow's backfill UI/CLI lets you choose whether to
  reprocess missing runs, failed runs, or all runs, and cap concurrent runs
  (https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/backfill.html).
  If the task reads "latest" data instead of its interval, a backfill silently
  produces wrong history.

## ML pipeline orchestration

Classic ETL and ML pipelines are both DAGs, but ML adds pressure points:

- **Big, typed artifacts.** Datasets, checkpoints and models are gigabytes;
  passing them through a metadata DB is not an option. ML orchestrators pass
  references or files in object storage and type the edges (dataset, model,
  metrics).
- **Heterogeneous compute.** A step may need 8 GPUs for an hour, the next a CPU
  for a second. Per-step images, resources and environments matter.
- **Caching and resumption.** Experiments repeat with one parameter changed;
  skipping unchanged steps and resuming from a failed step saves real money.
- **Lineage and evaluation gates.** Which data trained which model, and did it
  pass the evaluation threshold before promotion?
- **Dynamic fan-out.** One task per model, per fold, per dataset shard. The graph
  is not known until runtime.

The main frameworks, with dates:

- **Kubeflow Pipelines** (Kubeflow announced at KubeCon 2017; first release
  April 2018): every step is a container, pipelines are compiled to a spec and
  run on Kubernetes, with artifact tracking and caching
  (https://en.wikipedia.org/wiki/Kubeflow). It is the Kubernetes-native lineage.
- **Metaflow** (Netflix, open-sourced December 2019): a Python class with
  `@step` methods, artifacts persisted automatically between steps, local runs
  and production runs using the same code, and `resume` from a failed step
  (https://netflixtechblog.com/open-sourcing-metaflow-a-human-centric-framework-for-data-science-fa72e04a5d9;
  https://metaflow.org/).
- **Flyte** (built at Lyft from 2017, open-sourced January 2020): typed Python
  tasks and workflows, containerised execution, versioned entities and cached
  outputs (https://venturebeat.com/technology/lyft-releases-flyte-a-platform-for-maintaining-ai-workflows).
- **Managed ML pipelines**: Vertex AI Pipelines (adopts the Kubeflow Pipelines
  DSL), SageMaker Pipelines, Databricks Workflows, Azure ML pipelines.
- **Airflow for ML**: common and getting more common; Astronomer's 2025 report
  says over 35% of users with 5+ years of experience use Airflow for ML/AI. It
  works best when training is one task in a broader data DAG and artifacts go to
  object storage.

A useful decision rule (from the 2026 comparisons at
https://www.ajayk.sh/blog/ml-pipeline-orchestrators-airflow-kubeflow-prefect-dagster-2026/
and
https://iotdigitaltwinplm.com/ml-pipeline-orchestration-kubeflow-pipelines-vs-flyte-vs-metaflow-vs-argo-workflows-vs-airflow-2026/):
if the team is data-heavy and already runs Airflow, stay; if Kubernetes is the platform and steps are containers, Kubeflow or Argo; if a data scientist should never see the cluster, Metaflow; if typed, reproducible, expensive workflows need a platform team, Flyte; if the outputs are warehouse tables and models that people will ask about, Dagster's asset graph.

## The lineage in one table

| Generation | Unit | Trigger | Retry/backfill | Data awareness | Examples |
|---|---|---|---|---|---|
| Timer | command | clock | none (anacron: one catch-up) | none | cron, systemd timers, K8s CronJob |
| Task DAG | task | time or manual | per task, per interval | datasets/assets later | Oozie, Luigi, Azkaban, Airflow |
| Code-first | Python flow | time, event | configurable | optional | Prefect |
| Asset-first | data asset | schedule or sensor | per partition | native | Dagster, Airflow 3 assets |
| ML platform | typed step/artifact | time, event, API | per step, with cache | artifact lineage | Kubeflow, Flyte, Metaflow |

The practical lesson: pick the orchestrator your team will run, and then make
every task idempotent and every output a named partition. The lineage is real,
but the data corruption that orchestrators prevent (or cause) is decided at the
task level.

## Primary sources

- cron(8)/crontab(5): https://man7.org/linux/man-pages/man5/crontab.5.html,
  https://man7.org/linux/man-pages/man8/anacron.8.html
- V7 cron source: https://www.tuhs.org/cgi-bin/utree.pl?file=V7%2Fusr%2Fsrc%2Fcmd%2Fcron.c
- Cron history: https://cronradar.com/blog/history-of-cron
- Airflow project history: https://airflow.apache.org/docs/apache-airflow/stable/project.html
- Airflow DAGs, runs, backfills, XComs, architecture:
  https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html,
  https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dag-run.html,
  https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/backfill.html,
  https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/xcoms.html,
  https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html
- Airflow best practices:
  https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html
- Airflow 3 announcement:
  https://airflow.apache.org/blog/airflow-three-point-oh-is-here/
- Airflow 2.4 datasets:
  https://airflow.apache.org/blog/airflow-2.4.0/
- Task SDK: https://airflow.apache.org/docs/task-sdk/stable/
- Dagster assets:
  https://docs.dagster.io/guides/build/assets/defining-assets,
  https://docs.dagster.io/guides/build/partitions-and-backfills/partitioning-assets
- Dagster SDA announcement:
  https://dagster.io/blog/rebundling-the-data-platform
- Prefect history: https://www.prefect.io/docs/v3/get-started,
  https://medium.com/the-prefect-blog/positive-and-negative-data-engineering-a02cb497583d,
  https://medium.com/the-prefect-blog/prefect-is-open-source-744e3c00cf35
- Idempotency:
  https://docs.aws.amazon.com/wellarchitected/latest/framework/rel04-bp04.html,
  https://docs.confluent.io/kafka/design/delivery-semantics.html
- ML pipelines: https://en.wikipedia.org/wiki/Kubeflow,
  https://metaflow.org/, https://venturebeat.com/technology/lyft-releases-flyte-a-platform-for-maintaining-ai-workflows
- Adoption: https://ethical.institute/reports/state-of-ml-2024/,
  https://datatalks.club/blog/how-do-data-professionals-use-data-engineering-tools-and-practices.html,
  https://www.astronomer.io/press-releases/astronomer-releases-2025-state-of-airflow-report/
