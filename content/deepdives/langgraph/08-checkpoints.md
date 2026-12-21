# 08. Checkpoints: state, versions and the saver interface

> Scope: `libs/langgraph/langgraph/pregel/_checkpoint.py`, `libs/checkpoint/langgraph/checkpoint/base`, `memory`, `serde`, `libs/checkpoint-sqlite`, `libs/checkpoint-postgres`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph RUN["after_tick"]
        AW["apply_writes<br/>channels updated"] --> CC["create_checkpoint()<br/>id = uuid6(clock_seq=step)<br/>channel_values, channel_versions, versions_seen"]
        CC --> PUT["saver.put(config, checkpoint, metadata, new_versions)"]
        PW["put_writes(task_id, writes)"] --> LOG["saver.put_writes(config, writes, task_id, task_path)"]
    end
    subgraph KEY["key space"]
        TH["thread_id"] --> NS["checkpoint_ns<br/>(subgraph path)"]
        NS --> ID["checkpoint_id<br/>(monotonic uuid6)"]
    end
    PUT --> DB[("InMemory / SQLite / Postgres")]
    LOG --> DB
    DB --> LOAD["get_tuple(config)"]
    LOAD --> HY["channels_from_checkpoint()<br/>replay DeltaChannel history"]
    HY --> NEXT["next superstep"]
```

## What this part does

A checkpoint is a full snapshot of a graph run at one superstep: every channel's value and version, plus which versions each node has already seen. Checkpoints are what make interrupts, human-in-the-loop, time travel, crash recovery and durable threads possible.

The write log is the second half: a task's writes are saved **before** they are applied, so a run that dies between steps can tell which tasks finished and resume exactly there.

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/_checkpoint.py` | 755 | `empty_checkpoint`, `create_checkpoint`, `create_metadata_for_update_state_api`, DeltaChannel snapshot planning, transcript bookkeeping, `channels_from_checkpoint`. |
| `checkpoint/langgraph/checkpoint/base/__init__.py` | 915 | `Checkpoint`, `CheckpointMetadata`, `CheckpointTuple`, `BaseCheckpointSaver`, `writes_sort_key`, `get_checkpoint_id`, `get_checkpoint_metadata`, `empty_checkpoint`, `create_checkpoint`. |
| `checkpoint/langgraph/checkpoint/memory/__init__.py` | 966 | `InMemorySaver` / `InMemoryStore`: dict-backed reference saver. |
| `checkpoint/langgraph/checkpoint/serde/jsonplus.py` | 952 | `JsonPlusSerializer`: msgpack + JSON, typed extensions, allowlist. |
| `checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py` | 661 | `SqliteSaver`: one SQLite file, `checkpoints` and `writes` tables, a lock per connection. |
| `checkpoint-postgres/langgraph/checkpoint/postgres/base.py` | 879 | `BasePostgresSaver`: shared SQL, JSONB, pruning, `get_delta_channel_history`. |
| `checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py` | 679 | `PostgresSaver` (sync, psycopg, connection pool). |
| `checkpoint-postgres/langgraph/checkpoint/postgres/aio.py` | 800 | `AsyncPostgresSaver`. |

## How it works, step by step

### The Checkpoint record

```text
Checkpoint (TypedDict)
  v                : int                  format version (LATEST_VERSION = 4)
  id               : str                  uuid6, monotonic, unique
  ts               : str                  ISO 8601 timestamp
  channel_values   : dict[str, Any]       serialized channel snapshots
  channel_versions : dict[str, str|int]   per-channel version
  versions_seen    : dict[node, dict[channel, version]]
  updated_channels : list[str] | None
```

`CheckpointMetadata` adds `source` (`"input"`, `"loop"`, `"update"`, `"fork"`), `step`, `parents`, `run_id`. A `CheckpointTuple` bundles `config`, `checkpoint`, `metadata`, `parent_config` and `pending_writes`.

### Keys

A checkpoint is addressed by a `RunnableConfig` with `configurable`:

```text
thread_id       the conversation / run history
checkpoint_ns   the subgraph path ("node:task_id|child:task_id|...")
checkpoint_id   which checkpoint (omit for the latest)
```

`checkpoint_ns` is what lets every subgraph keep its own history inside the same thread. `recast_checkpoint_ns` strips task ids when a namespace is compared.

### Versions

Each channel gets a version every time its value changes. Versions only need to be monotonic. Two schemes exist:

- `BaseCheckpointSaver.get_next_version` default: integers `1, 2, 3, ...` (`None` starts at 1).
- SQLite / Postgres: `f"{next_v:032}.{random}"` strings, so two writers can never collide.
- `increment` in `pregel/_algo.py` is the fallback when there is no checkpointer.

`versions_seen[node][channel]` records the version a node has already consumed. `_triggers` compares it with the current `channel_versions` to decide whether the node runs again.

### create_checkpoint

Called by `_put_checkpoint` after every superstep:

1. Start from the previous checkpoint's `channel_versions` and `versions_seen`.
2. For every channel present in `channel_versions`, call `channel.checkpoint()` and store it in `channel_values` (channels that raise `EmptyChannelError` are skipped).
3. `id = id or str(uuid6(clock_seq=step))`: ids sort in superstep order, which makes "latest" a simple max.
4. For `DeltaChannel`s, `delta_channels_to_snapshot` decides which ones get a `_DeltaSnapshot` blob this time (see below).

### DeltaChannel snapshots

`DeltaChannel` does not store its full value. The checkpoint keeps a sentinel, and the value is rebuilt by replaying the writes of ancestor checkpoints. To bound the replay, `create_checkpoint` writes a `_DeltaSnapshot` when:

- a channel's update counter reaches `snapshot_frequency` (default 100), or
- the chain is 5000 supersteps long (`LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT`), or
- a write used `Overwrite`.

`channels_from_checkpoint` loads a checkpoint by walking ancestors through `saver.get_delta_channel_history`, which returns `{"writes": [...], "seed": value}` per channel: writes are ordered with `writes_sort_key` = `(task_path, task_id, idx)` so the fold matches live execution. Transcript channels are handled in the same walk (`_Transcript`, `TranscriptForks`).

### The saver interface

`BaseCheckpointSaver[V]` defines:

```text
get(config) / aget                 -> Checkpoint | None
get_tuple(config) / aget_tuple     -> CheckpointTuple | None
list(config, filter, before, limit) / alist
put(config, checkpoint, metadata, new_versions) -> RunnableConfig
put_writes(config, writes, task_id, task_path="")
delete_thread(thread_id) / adelete_thread
delete_for_runs(run_ids) / copy_thread / prune(strategy, ...)
get_transcript(thread_id, ns, id) / get_delta_channel_history(config, channel)
get_next_version(current, channel)
with_allowlist(extra)              # strict msgpack support
serde : SerializerProtocol
```

`put` returns the config of the stored checkpoint (with `checkpoint_id` set). `put_writes` stores `(task_id, channel, value)` rows; the special channels `__interrupt__`, `__resume__`, `__error__`, `__error_source_node__`, `__no_writes__` are indexed through `WRITES_IDX_MAP` so a later write replaces an earlier one instead of appending.

### Storage backends

- **InMemorySaver**: `defaultdict` of thread → namespace → checkpoint id, plus a writes map. For tests and demos.
- **SqliteSaver**: tables `checkpoints`, `writes`; a lock serializes access to the connection (`check_same_thread=False` is safe because of it). `AsyncSqliteSaver` uses `aiosqlite`.
- **PostgresSaver**: JSONB columns, a connection pool, `Pipeline` for batched writes, and pruning strategies. `AsyncPostgresSaver` uses psycopg's async connection.
- **Conformance**: `libs/checkpoint-conformance` is a shared test suite that declares capabilities and checks every saver against the same contract.

### Serialization

`JsonPlusSerializer` stores Python objects as JSON or msgpack with typed extensions for LangChain messages, `Send`, `Command`, `Interrupt`, `_DeltaSnapshot`, numpy and pandas objects, and so on. `STRICT_MSGPACK_ENABLED` adds an allowlist of trusted types, built from a graph's schemas at compile time, and a saver's `with_allowlist` applies it.

## Key data structures

```text
CheckpointTuple
  config        : RunnableConfig
  checkpoint    : Checkpoint
  metadata      : CheckpointMetadata
  parent_config : RunnableConfig | None
  pending_writes: list[PendingWrite] | None
  # PendingWrite = (task_id, channel, value)

_Transcript
  id    : str
  head  : int
  entries: list[(seq, message_id, value)]
```

## Pseudocode

```python
# after one superstep
def after_tick(loop):
    loop.updated_channels = apply_writes(loop.checkpoint, loop.channels, loop.tasks.values(),
                                         loop.checkpointer_get_next_version, loop.trigger_to_nodes)
    loop.checkpoint_pending_writes.clear()
    loop._put_checkpoint({"source": "loop"})


def _put_checkpoint(loop, metadata):
    new_versions = get_new_channel_versions(loop.checkpoint["channel_versions"], versions_of(loop.channels))
    loop.checkpoint = create_checkpoint(
        loop.checkpoint, loop.channels, loop.step,
        id=loop.checkpoint_id,                          # None unless addressed
        updated_channels=loop.updated_channels,
        get_next_version=loop.checkpointer_get_next_version,
        channels_to_snapshot=delta_channels_to_snapshot(loop.channels, loop.counters),
    )
    loop.checkpoint_metadata = get_checkpoint_metadata(loop.config, metadata)
    loop.checkpoint_config = loop.checkpointer.put(
        loop.checkpoint_config, loop.checkpoint, loop.checkpoint_metadata, new_versions
    )


# resuming
def __enter__(loop):
    loop.checkpoint = loop.checkpointer.get_tuple(config).checkpoint or empty_checkpoint()
    loop.channels, loop.managed = channels_from_checkpoint(loop.specs, loop.checkpoint)
    loop.step = loop.checkpoint["metadata"]["step"] + 1
    loop.stop = loop.step + recursion_limit + 1
    loop.checkpoint_pending_writes = savers_pending_writes(...)
    loop._first(input_keys, updated_channels)
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `checkpointer` | `compile(...)` / `Pregel(...)` | `None`, `True` (inherit from parent), `False` (disable), or a saver. |
| `thread_id` | config | Required to persist anything. |
| `checkpoint_id` | config | Addressed checkpoint (time travel). |
| `checkpoint_ns` | config | Subgraph namespace; set for you by the runtime. |
| `durability` | `stream(...)` | When `put` happens: per step (`sync`), in the background (`async`), or at exit. |
| `snapshot_frequency` | `DeltaChannel(...)` | Updates between `_DeltaSnapshot`s. |
| `serde` | saver constructor | Serializer, e.g. `EncryptedSerializer(JsonPlusSerializer(), cipher)`. |
| `prune` / `delete_thread` | saver | Housekeeping of old runs. |

## How it connects

- §03: channel `checkpoint()` / `from_checkpoint()` are what a checkpoint stores.
- §05: `__enter__` loads a checkpoint; `after_tick` saves one; `_suppress_interrupt` saves on exit.
- §06: `put_writes` is called by the runner's `commit`.
- §09: an interrupt is persisted as an `__interrupt__` write plus a checkpoint, which is what a resume reads.
- §14: the SQLite and Postgres savers are the production backends.

## Not confirmed

- The SQL and pruning details of the Postgres saver were read at a high level; the exact query plans are not documented here.
- Encryption (`EncryptedSerializer`) was read but not exercised.

