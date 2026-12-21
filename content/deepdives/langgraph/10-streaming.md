# 10. Streaming: from `stream()` to the v3 transformer pipeline

> Scope: `libs/langgraph/langgraph/pregel/main.py` (`stream`, `_output`, `stream_events`), `pregel/_messages.py`, `_tools.py`, `stream/*`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart LR
    subgraph RUN["one run"]
        E["loop._emit(mode, mapper, ...)"] --> Q["StreamProtocol / SyncQueue"]
        M["messages handler<br/>(LLM tokens)"] --> Q
        TO["tools handler<br/>(tool calls)"] --> Q
        C["custom writer<br/>(StreamWriter)"] --> Q
    end
    Q --> OUT["_output(stream_mode, print_mode, subgraphs, version)"]
    OUT -->|"v1"| Y1["payload<br/>or (mode, payload)<br/>or (ns, mode, payload)"]
    OUT -->|"v2"| Y2["{type, ns, data, interrupts?}"]
    Y2 --> V3["stream_events(version='v3')<br/>StreamMux -> transformers -> StreamChannels"]

    style V3 stroke-dasharray: 5 5
```

## What this part does

Streaming has two layers:

1. **`stream()`**: the run emits typed parts (`values`, `updates`, `messages`, `custom`, `checkpoints`, `tasks`, `debug`, `tools`) through a queue, and `_output` shapes them for the caller.
2. **The v3 pipeline** (`stream/`, used by `stream_events(version="v3")`): a `StreamMux` takes those parts as `ProtocolEvent`s, runs them through `StreamTransformer`s, and exposes the results as typed `StreamChannel`s on a `GraphRunStream`.

The v3 API is **deprecated** at this commit and will be removed in LangGraph 1.4.0; `stream()` with `stream_mode` and `version="v2"` is the supported path. It is documented here because it is a large part of the codebase.

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/main.py` | 4638 | `stream` / `astream`, `stream_events`, `_output`, `_pregel_stream_v3`. |
| `pregel/_messages.py` | 1233 | `add_messages`, `ensure_message_ids`, `StreamMessagesHandler`, `StreamMessagesHandlerV2`. |
| `pregel/_tools.py` | 268 | `StreamToolCallHandler`: `tools` stream mode for tool calls. |
| `stream/_mux.py` | 523 | `StreamMux`: event log, transformer registration, projection wiring. |
| `stream/_types.py` | 330 | `ProtocolEvent`, `StreamTransformer` (sync and async hooks). |
| `stream/run_stream.py` | 736 | `GraphRunStream`, `AsyncGraphRunStream`, `SubgraphRunStream`, `AsyncSubgraphRunStream`. |
| `stream/stream_channel.py` | 341 | `StreamChannel`: a bounded, multi-consumer queue with `tee` / `atee`. |
| `stream/transformers.py` | 1057 | Built-in transformers: Values, Updates, Messages, Custom, Checkpoints, Tasks, Debug, Subgraph, Lifecycle. |
| `stream/_convert.py` | 32 | `convert_to_protocol_event`: v2 part → `ProtocolEvent`. |

## How it works, step by step

### Stream modes in `stream()`

`stream_mode` is one mode or a list. `StateGraph` compiles with `"updates"`; a subgraph invoked as a node defaults to `"values"`. Each mode is produced by a different `_emit` call:

| Mode | Emitted when | Payload |
|---|---|---|
| `values` | after each step (and on interrupt) | full state, including `__interrupt__` |
| `updates` | per task, as writes are committed | `{node: update}` (or `{__interrupt__: ...}`) |
| `messages` | LLM token callbacks | `(token, metadata)` from the messages handler |
| `custom` | node calls `StreamWriter` | whatever the node writes |
| `checkpoints` | each saved checkpoint | `{config, values, metadata, next, tasks, ...}` |
| `tasks` | task start and finish | `{id, name, input, triggers, result/error, interrupts}` |
| `debug` | every internal event | checkpoints, tasks and results, verbose |
| `tools` | tool call start / delta / end | tool call events |

The queue is a `SyncQueue` (a deque plus an `Event`) or `AsyncQueue`; `stream.put` is the writer handed to the loop as a `StreamProtocol(callable, modes)`.

### Output shaping

`_output(stream_mode, print_mode, subgraphs, getter, empty_exc, version, ...)` drains the queue and yields:

- `version="v1"`: the raw payload, or `(mode, payload)` when several modes are requested, or `(ns, mode, payload)` when `subgraphs=True`.
- `version="v2"`: `{"type": mode, "ns": ns, "data": payload}`; `values` parts get `"interrupts"` popped out of the state and into a typed field.
- `print_mode`: the same parts printed to the console, never yielded.

`ns` is the namespace tuple of the emitting subgraph (`("node:task_id", ...)`).

### Messages and tools

`StreamMessagesHandler` is a LangChain callback handler installed on the run's callback manager when `messages` is requested. It sees `on_llm_new_token` and emits `(token, metadata)` through the stream, tagged with the namespace of the node that produced it. `StreamMessagesHandlerV2` is the v2 protocol variant used when `version="v2"` and the config requests it. `StreamToolCallHandler` does the same for tool calls in `tools` mode.

### The v3 pipeline

`stream_events(version="v3")` warns that it is deprecated, then calls `_pregel_stream_v3`:

1. It collects the stream modes the registered transformers need (`required_stream_modes`), and runs `stream()` with exactly those modes and `subgraphs=True`.
2. It builds a `StreamMux` with built-in transformers (`ValuesTransformer`, `UpdatesTransformer`, `MessagesTransformer`, `SubgraphTransformer`, `LifecycleTransformer`) plus compile-time `stream_transformers` and call-site `transformers=`.
3. Each raw part is converted to a `ProtocolEvent` (`{"type": "event", "method": mode, "params": {namespace, timestamp, data, interrupts?}}`).
4. The mux dispatches each event to every transformer's `process` (or `aprocess`), which update their projections.
5. Projections that are `StreamChannel`s are exposed as attributes on the returned `GraphRunStream` (`run.messages`, `run.values`, ...) and consumed with normal iteration or `tee()`. `run.output`, `run.interrupted` and `run.interrupts` work regardless of transformers.

`StreamTransformer` is the extension point: `init()`, `process(event) -> bool`, optional `finalize()` / `fail()`, async variants, `requires_async`, `_native` (expose projection keys directly on the run), and `required_stream_modes` (which modes the graph must stream for it to work).

## Key data structures

```text
ProtocolEvent
  type    : "event"
  event_id: str (optional)
  seq     : int (optional, assigned by root StreamMux)
  method  : str          # a StreamMode
  params  : {namespace: list[str], timestamp: int, data: Any, interrupts?: tuple}

StreamChannel[T]
  name, maxlen, buffer
  push(item), close(), fail(err)
  __iter__(), __aiter__(), tee(n), atee(n)

GraphRunStream
  mux, output, interrupted, interrupts
  __getattr__(name) -> StreamChannel   # projection by name
  interleave(*names)                  # merge several projections
```

## Pseudocode

```python
# v1 / v2 streaming
def stream(self, input, config, stream_mode, version, ...):
    queue = SyncQueue()
    with SyncPregelLoop(input, stream=StreamProtocol(queue.put, modes), ...) as loop:
        while loop.tick():
            for _ in runner.tick(...):
                yield from _output(stream_mode, print_mode, subgraphs, queue.get,
                                   queue.Empty, version)
            loop.after_tick()
    yield from _output(...)

# v3 streaming (deprecated)
def _pregel_stream_v3(self, input, config, transformers):
    modes = collect_required_stream_modes(transformers)
    mux = StreamMux(builtin_transformers + self.stream_transformers + transformers)
    run = GraphRunStream(mux, input, config)
    for part in self.stream(input, config, stream_mode=modes, subgraphs=True):
        mux.dispatch(convert_to_protocol_event(part))
    return run
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `stream_mode` | `stream(...)` | One mode or a list; defaults to the graph's `stream_mode`. |
| `version` | `stream(...)` / `stream_events(...)` | `"v1"` (raw), `"v2"` (typed parts), `"v3"` (deprecated transformer pipeline). |
| `subgraphs` | `stream(...)` | Include nested namespaces. |
| `print_mode` | `stream(...)` | Also print parts to the console. |
| `output_keys` | `stream(...)` | Restrict which channels are streamed. |
| `stream_eager` | `Pregel(...)` | Emit parts as soon as they exist. |
| `transformers` | `compile(...)` / `stream_events(...)` | Extra v3 transformers. |
| `stream_transformers` | `Pregel(...)` | Compile-time transformers. |

## How it connects

- §05: `_emit` is called from `tick`, `after_tick`, `put_writes` and `_suppress_interrupt`.
- §06: task start/finish events come from the runner's commit path.
- §09: the final interrupt part is emitted when the run ends.
- §04: `stream_mode`, `stream_channels` and `stream_transformers` are set on the `Pregel` object.

## Not confirmed

- Each transformer's projection semantics were read at a high level; the exact fields of every projection are not listed here.
- v3 is deprecated, so its details may differ from the migration guide's final shape.
