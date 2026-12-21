# 16. The source tree: a map of the monorepo

> Scope: the whole repository at commit 88bcebd. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    ROOT["langgraph monorepo"]
    ROOT --> L["libs/langgraph<br/>the core engine (108,918 lines)"]
    ROOT --> CK["libs/checkpoint<br/>saver + store interfaces, memory, serde (10,778)"]
    ROOT --> CS["libs/checkpoint-sqlite<br/>SQLite savers and stores (8,019)"]
    ROOT --> CP["libs/checkpoint-postgres<br/>Postgres savers, stores, pgvector (9,534)"]
    ROOT --> CC["libs/checkpoint-conformance<br/>shared saver test suite (3,705)"]
    ROOT --> PB["libs/prebuilt<br/>create_react_agent, ToolNode (13,044)"]
    ROOT --> CLI["libs/cli<br/>langgraph.json, dev/build/deploy (24,584)"]
    ROOT --> SDK["libs/sdk-py<br/>langgraph_sdk HTTP client (37,716)"]
    ROOT --> JS["libs/sdk-js<br/>moved to langgraphjs (README only)"]
    ROOT --> EX["examples/, docs/"]
```

## What this part does

LangGraph is not one package: it is a set of independently versioned Python packages plus the JS SDK pointer. `pip install langgraph` pulls in `langgraph-checkpoint`, `langgraph-sdk`, `langgraph-prebuilt` and `langchain-core`; the SQLite and Postgres backends are separate installs.

The core package is `libs/langgraph`, and almost everything in this guide lives in it.

## File map

| Path | Python files | Lines | What it is |
|---|---|---|---|
| `libs/langgraph` | 169 | 108,918 | Core package plus its tests: the importable `langgraph/` tree is 30,862 lines, `tests/` 76,552, `bench/` 1,504. |
| `libs/checkpoint` | 24 | 10,778 | Saver/store base classes, `InMemorySaver`, serde, memory store. |
| `libs/checkpoint-sqlite` | 19 | 8,019 | `SqliteSaver`, `AsyncSqliteSaver`, `SqliteStore`, delta queries. |
| `libs/checkpoint-postgres` | 20 | 9,534 | `PostgresSaver`, `AsyncPostgresSaver`, `PostgresStore` (pgvector), shallow saver. |
| `libs/checkpoint-conformance` | 19 | 3,705 | Capability detection and spec tests shared by all savers. |
| `libs/prebuilt` | 25 | 13,044 | `create_react_agent`, `ToolNode`, `ValidationNode`, tool helpers. |
| `libs/cli` | 74 | 24,584 | `langgraph` command line, config validation, Dockerfile generation, deploy. |
| `libs/sdk-py` | 137 | 37,716 | `langgraph_sdk`: async and sync HTTP clients, streaming, schemas. |
| `libs/sdk-js` | 0 | 0 | README only; the JS SDK moved to `langchain-ai/langgraphjs`. |
| root + `.github` + `examples` + `docs` | 5 | 1,134 | Example scripts, redirect generator, CI checks. |

Total at this commit: **492 Python files, 217,432 lines**.

## How it works, step by step

### Inside `libs/langgraph/langgraph`

The importable package is 30,862 lines; the rest of `libs/langgraph` is tests and benchmarks.

```text
langgraph/
  graph/       3,099 lines   StateGraph, CompiledStateGraph, BranchSpec, messages, ui
  pregel/     16,791 lines   the runtime: main.py, _loop, _algo, _runner, _retry, _checkpoint, remote
  stream/      3,072 lines   the v3 streaming pipeline (deprecated)
  channels/    1,718 lines   BaseChannel and the concrete state cells
  func/          620 lines   entrypoint / task
  managed/        58 lines   ManagedValue, RemainingSteps, IsLastStep
  utils/           8 lines   re-exports
  _internal/   2,944 lines   config, runnable helpers, serde, pydantic, queue, scratchpad
  types.py     1,171 lines   Interrupt, Command, Send, RetryPolicy, CachePolicy, PregelExecutableTask
  callbacks.py   394
  runtime.py     310
  errors.py      301
  config.py      175
  constants.py    64
  warnings.py     77
  typing.py       48
  version.py      12
```

`pregel/main.py` alone is 4,638 lines and `_loop.py` 2,272: the two biggest files of the core. The package version at this commit is `1.3.5` (`pyproject.toml`).

### Dependency direction

```text
langgraph (core)
   ├── depends on langgraph-checkpoint, langgraph-sdk, langgraph-prebuilt, langchain-core, xxhash
langgraph-prebuilt
   └── depends on langgraph
langgraph-checkpoint-{sqlite,postgres}
   └── depend on langgraph-checkpoint
langgraph-cli
   └── drives the server, not imported by it
langgraph-sdk
   └── standalone HTTP client (no dependency on the core)
```

The core imports the prebuilt and SDK packages, so the install graph and the source graph are not the same: `libs/prebuilt` and `libs/sdk-py` can import the core, but the core also imports them.

### Where to start reading

| You want to understand... | Start at |
|---|---|
| the user-facing API | `graph/state.py`, `types.py` |
| how a graph is compiled | `graph/state.py` (`compile`, `attach_*`) → `pregel/main.py` (`Pregel.__init__`) |
| how a step runs | `pregel/_loop.py` (`tick`, `after_tick`) → `pregel/_algo.py` (`prepare_next_tasks`, `apply_writes`) → `pregel/_runner.py` (`tick`, `commit`) |
| state semantics | `channels/*` |
| durability | `pregel/_checkpoint.py` + `libs/checkpoint` |
| human-in-the-loop | `types.py` (`interrupt`) + `pregel/_loop.py` (`_first`) |
| streaming | `pregel/main.py` (`stream`) + `stream/*` |
| the shortcuts | `libs/prebuilt` |
| the wire protocol | `libs/sdk-py` + `pregel/remote.py` |

### Tests and tooling

Every package has its own `tests/` directory and `pyproject.toml`; `libs/checkpoint-conformance` is the only test-only package. `Makefile` at the root orchestrates lint/test across packages, and `.github/workflows` runs them. `docs/` holds documentation and redirect generation, `examples/` holds standalone scripts.

## Key data structures

```text
repository at 88bcebd
  9 packages under libs/  (+ sdk-js as a README)
  492 Python files
  217,432 lines of Python

core runtime split
  graph/     declarative layer
  pregel/    execution engine
  channels/  state cells
  stream/    event projection (deprecated v3)
```

## Pseudocode

```text
# how the guide maps onto the tree
01 public API        types.py, constants.py, graph/__init__.py
02 graph builder     graph/state.py, _node.py, _branch.py, message.py, ui.py
03 channels          channels/*, managed/*
04 compile           pregel/main.py (Pregel, NodeBuilder), _read.py, _validate.py
05 execution loop    pregel/_loop.py, main.py (stream), _io.py, _executor.py
06 tasks/runner      pregel/_algo.py, _runner.py
07 retry/cache/call  pregel/_retry.py, _call.py, types.py
08 checkpoints       pregel/_checkpoint.py, libs/checkpoint
09 interrupts        types.py (interrupt), _loop.py, _task_status.py
10 streaming         main.py (stream_events), stream/*, _messages.py
11 functional API    func/__init__.py
12 prebuilt          libs/prebuilt
13 remote/SDK        pregel/remote.py, libs/sdk-py
14 backends          libs/checkpoint-sqlite, libs/checkpoint-postgres, libs/checkpoint-conformance
15 CLI               libs/cli
16 this map          the repository
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `pyproject.toml` per package | `libs/*` | Version, dependencies, extras, tooling config. |
| `Makefile` | root | Lint, format and test entry points. |
| `.github/workflows` | root | CI per package. |
| `langgraph.json` | a project, not this repo | How a deployed graph is described (§15). |

## How it connects

- Every earlier section is a view of one part of this tree.
- §08 and §14 are `libs/checkpoint*`; §12 is `libs/prebuilt`; §13 is `libs/sdk-py`; §15 is `libs/cli`.
- The core (`libs/langgraph`) is the subject of §01–§11.

## Not confirmed

- The repository is a moving target: these numbers are exact only at commit 88bcebd.
- The 5 root-level Python files (examples, docs redirects, CI scripts) are counted in the total but not described individually.
