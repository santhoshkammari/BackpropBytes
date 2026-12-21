# LangGraph from its source code

> Source: LangGraph `main` at commit 88bcebd (`88bcebd3ffcc98d1ddc0ec80ce65283b8f43e99e`, 19 Dec 2026). Every claim in this guide comes from reading that code. Where something could not be confirmed, the section says so under "Not confirmed".

## How this guide was made

1. The LangGraph monorepo was cloned and measured: 492 Python files, 217,432 lines.
2. The core runtime was cut into subsystems: builder, channels, compile, loop, tasks/runner, policies, checkpoints, interrupts, streaming, functional API.
3. The surrounding packages were covered too: prebuilt agents, the remote graph and SDK, the persistence backends, the CLI.
4. Each section was written from the pinned source, with file paths and line counts at that commit.
5. The sections are stitched here whole. Nothing is summarized or merged.

Read this page first for the whole picture, then go to any section. Every section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What LangGraph is, in one line

LangGraph runs a graph of Python functions as a durable state machine: a central loop executes nodes in supersteps, channels hold the state, and checkpoints make every step resumable.

## The 6 big ideas

| Idea | What it means in plain words | Section |
|---|---|---|
| **Supersteps** | Nodes run in parallel within a step, but they only see the state from before the step. Writes are applied at the boundary. This is the Pregel / BSP model. | §05 |
| **Channels are the state** | Each state field is a small object with an `update`, a `get` and a reducer. A plain field is `LastValue` (one writer per step); a list with `operator.add` folds writes. | §03 |
| **Every step is checkpointed** | Checkpoints hold channel values and versions; a write log records which task wrote what. A crashed or interrupted run resumes from the exact task. | §08, §09 |
| **Tasks are deterministic** | A task id is a hash of checkpoint id, namespace, step, node and triggers, so the same task gets the same id on a replay and its saved writes are reused. | §06 |
| **Interrupts are just writes** | `interrupt()` raises; the question is stored as `__interrupt__`; a resume stores `__resume__`; the node reruns from its start and gets the answer. | §09 |
| **Streaming is a projection** | The run emits typed parts into a queue. `stream_mode` selects them; the v3 pipeline routes them through transformers into typed channels. | §10 |

## The execution model in one picture

```mermaid
flowchart TD
    IN["input / Command"] --> FIRST["PregelLoop.__enter__<br/>load checkpoint, channels<br/>_first(): map input to writes"]
    FIRST --> TICK{"tick()<br/>prepare_next_tasks"}
    TICK -->|"no tasks"| DONE["done"]
    TICK -->|"tasks"| RUN["PregelRunner.tick<br/>run tasks concurrently"]
    RUN --> COMMIT["commit()<br/>put_writes(task_id, writes)"]
    COMMIT --> AFTER["after_tick()<br/>apply_writes(channels)<br/>_put_checkpoint(source=loop)"]
    AFTER --> TICK
    AFTER -->|"interrupt_before / after"| STOP["GraphInterrupt<br/>saved and surfaced"]
    TICK -->|"step > stop"| OOS["out_of_steps<br/>GraphRecursionError"]
    STOP --> RESUME["Command(resume=...)<br/>on the same thread"]
    RESUME --> FIRST
```

## The sections

| # | Section | Covers |
|---|---|---|
| 01 | Public API and core types | `types.py`, `constants.py`, the package surface |
| 02 | The graph builder | `StateGraph`, nodes, edges, branches, `compile` |
| 03 | Channels | `BaseChannel` and every concrete channel, managed values |
| 04 | Compiling into Pregel | `PregelNode`, `NodeBuilder`, `Pregel.__init__`, validation |
| 05 | The execution loop | `PregelLoop`, supersteps, `tick`, `after_tick`, checkpoint saving |
| 06 | Tasks and the runner | `prepare_next_tasks`, task ids, `PregelRunner`, `commit` |
| 07 | Retry, timeout, cache, `Call` | policies around each task, `@task` futures |
| 08 | Checkpoints | the checkpoint record, versions, savers, delta channels |
| 09 | Interrupts | `interrupt()`, `Command(resume=...)`, breakpoints |
| 10 | Streaming | `stream_mode`, `_output`, the v3 transformer pipeline |
| 11 | The functional API | `@entrypoint`, `@task`, `entrypoint.final` |
| 12 | Prebuilt agents | `create_react_agent`, `ToolNode`, `tools_condition` |
| 13 | RemoteGraph and the SDK | `RemoteGraph`, `langgraph_sdk` client and streaming |
| 14 | Persistence backends | SQLite, Postgres, stores, serde, conformance |
| 15 | The CLI | `langgraph.json`, `dev`, `build`, `dockerfile`, `up` |
| 16 | The source tree | the monorepo map and where to start reading |

## The package in one picture

```mermaid
flowchart LR
    SG["StateGraph<br/>(graph/state.py)"] -->|compile| P["Pregel<br/>(pregel/main.py)"]
    FA["@entrypoint / @task<br/>(func/)"] --> P
    P --> LOOP["PregelLoop<br/>(_loop.py)"]
    P --> RUN["PregelRunner<br/>(_runner.py)"]
    LOOP --> ALGO["prepare / apply<br/>(_algo.py)"]
    RUN --> RETRY["retry / timeout<br/>(_retry.py)"]
    LOOP --> CKPT["checkpoint + writes<br/>(_checkpoint.py)"]
    CKPT --> SAVER["BaseCheckpointSaver<br/>(libs/checkpoint)"]
    SAVER --> SQL["SQLite"]
    SAVER --> PG["Postgres"]
    P --> STR["stream parts<br/>(stream/)"]
    PB["create_react_agent<br/>(libs/prebuilt)"] --> SG
    RG["RemoteGraph<br/>(pregel/remote.py)"] --> SDK["langgraph_sdk"]
```

## Conventions

- Code references are given as paths relative to the repository root, e.g. `libs/langgraph/langgraph/pregel/_loop.py`.
- Line counts are for the file at commit 88bcebd.
- Reserved channel names are written as `__interrupt__`, `__resume__`, `__error__`, `__pregel_tasks`.
- "Not confirmed" lists what was read only at a high level or could not be verified from the source alone.
- The guide covers the Python implementation. `libs/sdk-js` is a README pointing to another repository at this commit.
