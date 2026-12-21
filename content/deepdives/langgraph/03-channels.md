# 03. Channels: the state cells a superstep reads and writes

> Scope: `libs/langgraph/langgraph/channels/*` and `managed/*`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph STEP["one superstep"]
        R["tasks read channels<br/>get() / is_available()"]
        T["tasks run and produce writes<br/>(channel, value)"]
        A["apply_writes()<br/>groups writes by channel"]
        U["channel.update(values) -> bool"]
        C["channel.consume()<br/>for channels that were read"]
        F["channel.finish()<br/>when nothing is left to trigger"]
    end
    R --> T --> A --> U --> C --> F
    U -->|"True"| V["bump channel_versions[channel]<br/>mark channel updated"]
    V --> N["updated channels trigger nodes<br/>on the next step"]
```

## What this part does

A channel is one cell of graph state. It owns a value, accepts a batch of writes for one superstep, and decides what the next value is. Everything else in the engine is scheduling around this contract: nodes read channels, write to channels, and the loop applies the writes at the end of a step.

Channels are also where LangGraph's concurrency semantics live. A `LastValue` channel rejects two writers in one step; a `BinaryOperatorAggregate` folds them; a `NamedBarrierValue` waits until every named producer has written.

## File map

| Path | Lines | Channel | Semantics |
|---|---|---|---|
| `channels/base.py` | 119 | `BaseChannel` | The abstract contract: `copy`, `checkpoint`, `from_checkpoint`, `get`, `is_available`, `update`, `consume`, `finish`. |
| `channels/last_value.py` | 149 | `LastValue`, `LastValueAfterFinish` | Stores the last value; at most one write per step. The second waits for `finish()` and clears on `consume()`. |
| `channels/any_value.py` | 70 | `AnyValue` | Stores the last write, assuming concurrent writes are equal. |
| `channels/ephemeral_value.py` | 77 | `EphemeralValue` | Stores one step's value and clears on the next empty update. `guard=False` accepts several writes. |
| `channels/untracked_value.py` | 71 | `UntrackedValue` | Like `EphemeralValue` but never checkpointed. |
| `channels/binop.py` | 315 | `BinaryOperatorAggregate` | Folds writes with a binary reducer. Handles `Overwrite` and an indexed fast path for message reducers. |
| `channels/delta.py` | 240 | `DeltaChannel` | Reducer channel that stores only a sentinel; state is rebuilt by replaying ancestor writes. |
| `channels/named_barrier_value.py` | 165 | `NamedBarrierValue`, `NamedBarrierValueAfterFinish` | Waits for a known set of names; used for fan-in joins. |
| `channels/topic.py` | 92 | `Topic` | A list of writes, optionally accumulated across steps. `__pregel_tasks` uses it for `Send` packets. |
| `channels/transcript.py` | 391 | `TranscriptChannel` | Message list stored as an append-only transcript; the checkpoint keeps a pointer. |
| `managed/base.py` | 31 | `ManagedValue` | State computed per step, not stored: `get(scratchpad)`. |
| `managed/is_last_step.py` | 32 | `IsLastStep`, `RemainingSteps` | `step == stop - 1`, and `stop - step`. |

## How it works, step by step

### The contract

`BaseChannel` has three type parameters: `Value` (what readers get), `Update` (what writers send), `Checkpoint` (what is stored). The important methods:

- `update(values: Sequence[Update]) -> bool`: apply one superstep's writes for this channel. Return `True` if the channel changed. Called even with an empty sequence, which is how a channel learns "a new step happened".
- `get() -> Value`: read it. Raise `EmptyChannelError` if it has no value.
- `is_available() -> bool`: can it be read? Default implementation calls `get()` and catches.
- `consume() -> bool`: a subscribed task has run against this value. `LastValueAfterFinish` uses it to clear.
- `finish() -> bool`: the run is about to end. `LastValueAfterFinish` uses it to publish.
- `checkpoint()` / `from_checkpoint(x)` / `copy()`: serialize and restore.

`apply_writes` in `_algo.py` is the only caller that matters: it groups task writes by channel, calls `update(vals)` once per channel, then `consume()` on every channel a task read, then `finish()` if no updated channel can trigger anything.

### The concrete channels

- **LastValue**: `update` raises `InvalidUpdateError` on more than one write. Most state fields are this, so writing the same key from two parallel nodes is an error unless the field has a reducer.
- **EphemeralValue**: holds a value for exactly one step. The next `update([])` clears it and returns `True`. Routing channels (`branch:to:<node>`) are ephemeral: each edge write is consumed once.
- **AnyValue**: never guards; the last write wins. Used where concurrent writes are known to be identical.
- **UntrackedValue**: same as ephemeral but `checkpoint()` returns `MISSING`, so its value is never persisted. `put_writes` also strips writes to these channels before saving.
- **BinaryOperatorAggregate**: `value = reduce(operator, [value, *values])`. Two special cases: an `Overwrite(value)` write replaces the accumulated value (only one per step allowed), and reducers registered with an indexed fast path (like `add_messages`) use `_IndexedMessageCache` to merge lists by id instead of re-running the reducer over the whole list.
- **NamedBarrierValue**: `update` collects names; `get` succeeds only when every expected name has been seen; `consume` resets. This is the fan-in join from §02.
- **Topic**: a list channel. `accumulate=False` empties it each step. `__pregel_tasks` is `Topic(Send, accumulate=False)`.
- **DeltaChannel**: stores `MISSING` in `channel_values` most of the time. Its real value is the fold of all ancestor writes since the last `_DeltaSnapshot`. Reducers must be batching-invariant: `r(r(s, xs), ys) == r(s, xs + ys)`. A snapshot is written every `snapshot_frequency` updates (default 100) or every 5000 supersteps.
- **TranscriptChannel**: keeps messages in an append-only transcript keyed by `(seq, message_id, value)`, and the checkpoint holds `(transcript_id, head)`. An edit below the head forks the transcript; an append extends it. It needs a saver that implements `get_transcript`.

### Managed values

A managed value is not stored state; it is computed when a task reads it. `ManagedValue.get(scratchpad)` gets the per-task `PregelScratchpad`, which carries `step`, `stop`, counters and resume values. `RemainingSteps` is `stop - step`; `IsLastStep` is `step == stop - 1`. They live in `managed/`, are injected like channels, and are rejected in input/output schemas.

## Key data structures

```text
BaseChannel[Value, Update, Checkpoint]
  typ     declared type
  key     channel name (set when the schema is converted)

PregelScratchpad
  step, stop
  call_counter, interrupt_counter, subgraph_counter  (atomic counters)
  get_null_resume(consume), resume: list[Any]

DeltaChannel
  value, reducer, snapshot_frequency, _indexed_reducer, _idx

NamedBarrierValue
  names: set[Value]   expected producers
  seen:  set[Value]   those that wrote
```

## Pseudocode

```python
# simplified apply_writes
def apply_writes(checkpoint, channels, tasks, get_next_version, trigger_to_nodes):
    for task in tasks:
        checkpoint["versions_seen"].setdefault(task.name, {}).update(
            {c: checkpoint["channel_versions"][c] for c in task.triggers}
        )
    for chan in {c for t in tasks for c in t.triggers}:
        if channels[chan].consume():
            checkpoint["channel_versions"][chan] = next_version()

    grouped = defaultdict(list)
    for task in tasks:
        for chan, val in task.writes:
            if chan in channels:
                grouped[chan].append(val)

    updated = set()
    for chan, vals in grouped.items():
        if channels[chan].update(vals):
            checkpoint["channel_versions"][chan] = next_version()
            if channels[chan].is_available():
                updated.add(chan)
    # empty update tells untouched channels a step passed
    for chan in channels:
        if channels[chan].is_available() and chan not in updated:
            if channels[chan].update([]):
                updated.add(chan)
    # finish when nothing can trigger another step
    if updated.isdisjoint(trigger_to_nodes):
        for chan in channels:
            if channels[chan].finish():
                updated.add(chan)
    return updated
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `guard` | `EphemeralValue`, `UntrackedValue` | `True` rejects multiple writes per step; `False` lets the last one win. |
| `accumulate` | `Topic` | Keep values across steps instead of clearing. |
| `operator` | `BinaryOperatorAggregate` | Any two-argument reducer; `Overwrite` bypasses it. |
| `snapshot_frequency` | `DeltaChannel` | Updates between full snapshots (default 100). |
| `LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT` | env | System-wide cap on replay depth (default 5000). |
| `Annotated[..., RemainingSteps]` | state schema | Injects a managed value into a node. |

## How it connects

- §02 turns schema annotations into these channel instances.
- §05's `apply_writes` is the update cycle described above.
- §06's `put_writes` persists the writes; §08's `create_checkpoint` stores channel snapshots (including `_DeltaSnapshot` blobs).
- §09's interrupt machinery lives in the same write log: `INTERRUPT` and `RESUME` are reserved channels, not graph channels.
- §10 streams channel updates as `values` events by reading the channels after each step.

## Not confirmed

- `transcript.py` is marked beta in the source; this guide describes the contract in its docstring, not every fork rule in its 391 lines.
- `delta.py` is marked beta too; the exact on-disk representation is explicitly not stable at this commit.
