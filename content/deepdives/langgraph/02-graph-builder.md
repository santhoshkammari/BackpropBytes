# 02. The graph builder: StateGraph, nodes, edges and branches

> Scope: `libs/langgraph/langgraph/graph/state.py`, `_node.py`, `_branch.py`, `message.py`, `ui.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart LR
    subgraph BUILD["StateGraph (builder)"]
        S["state_schema / input_schema / output_schema / context_schema"]
        N["nodes: name -> StateNodeSpec"]
        E["edges: set of (start, end)"]
        W["waiting_edges: (starts..., end)"]
        B["branches: start -> name -> BranchSpec"]
        C["channels + managed values<br/>(from schema annotations)"]
    end
    S --> C
    N --> E
    B --> W
    BUILD -->|".compile(checkpointer, cache, store, ...)"| CSG["CompiledStateGraph (a Pregel)"]
    CSG --> A1["attach_node: PregelNode + branch:to:node channel"]
    CSG --> A2["attach_edge: branch:to:end write, join channel for fan-in"]
    CSG --> A3["attach_branch: BranchSpec.run(writer, reader)"]
```

## What this part does

`StateGraph` is the declarative layer. You describe a graph with node names, edges and conditional edges; `compile()` translates that description into a `Pregel` instance where every node is a `PregelNode`, every edge is a channel write, and every branch is a runnable that decides which channel to write next.

Nothing here executes the graph. The builder only records intent, checks it, and hands a fully wired `CompiledStateGraph` to the runtime described in §04 and §05.

## File map

| Path | Lines | What it does |
|---|---|---|
| `graph/state.py` | 1995 | `StateGraph` (builder), `CompiledStateGraph` (a `Pregel` subclass), schema-to-channel conversion (`_get_channels`, `_get_channel`, `_is_field_channel`, `_is_field_binop`, `_is_field_managed_value`), JSON schema generation. |
| `graph/_node.py` | 103 | `StateNodeSpec` dataclass and the `StateNode` union of accepted callable shapes. |
| `graph/_branch.py` | 225 | `BranchSpec`: a path runnable plus an optional `path_map` from return value to node name. |
| `graph/message.py` | 537 | `MessagesState`, `MessageGraph`, and `add_messages` (a reducer over messages). |
| `graph/ui.py` | 227 | `UIMessage` / `RemoveUIMessage`, `push_ui_message`, `delete_ui_message`, `ui_message_reducer`: state entries a front end renders as components. |

## How it works, step by step

### Schemas become channels

`StateGraph.__init__` stores four schemas: `state_schema`, `input_schema`, `output_schema` and `context_schema`. It then calls `_add_schema` for the first three. Input and output are added with `allow_managed=False`.

`_add_schema` runs `_get_channels(schema)`:

- If the schema has no `__annotations__`, the whole schema is one channel named `ROOT` (`__root__`).
- Otherwise each annotated field is converted by `_get_channel(name, annotation)`:
  1. If the annotation carries a managed value metadata (`RemainingSteps`, `IsLastStep`), it becomes a managed value.
  2. Else if the annotation carries a `BaseChannel` instance (or subclass) in `Annotated[...]` metadata, that channel is used. A `DeltaChannel` gets the outer type injected.
  3. Else if the last metadata item is a two-argument callable, it becomes a `BinaryOperatorAggregate` (the reducer).
  4. Else the field gets a plain `LastValue`.

So `Annotated[list, operator.add]` becomes a `BinaryOperatorAggregate`, `Annotated[list, add_messages]` becomes `BinaryOperatorAggregate` with the `add_messages` reducer, and a bare `int` becomes `LastValue`.

### Nodes

`add_node` has several overloads, all landing in one implementation. It accepts:

- a callable (sync or async), a `Runnable`, or a name plus callable,
- `defer`, `metadata`, `input_schema`, `retry_policy`, `cache_policy`, `error_handler`, `destinations`, `timeout`, `trace_policy`.

It does three notable things:

1. It infers the node's input schema from the first parameter's type hint, and infers `ends` from a `Command[...]` return annotation (`Literal` of destinations).
2. An `error_handler` is registered as a separate node named `__error_handler__<node>` with `is_error_handler=True`, and the node's `error_handler_node` points at it.
3. Each node becomes a `StateNodeSpec` holding the runnable and all policies.

`set_node_defaults(...)` stores graph-wide defaults applied at compile time. Retry and timeout defaults apply to every node including handlers; cache and error-handler defaults apply only to regular nodes.

### Edges and branches

- `add_edge(start, end)` records `(start, end)`. `start` can be a list: that is a fan-out from several nodes into one, stored in `waiting_edges`.
- `add_conditional_edges(source, path, path_map)` builds a `BranchSpec.from_path(path, path_map)` and stores it under `branches[source][name]`.
- `set_entry_point(key)` is `add_edge(START, key)`; `set_finish_point(key)` is `add_edge(key, END)`.
- `add_sequence(nodes)` chains nodes and inserts a `START` edge and an `END` edge.

`BranchSpec` is a `NamedTuple(path, ends, input_schema)`. `from_path` coerces `path_map` (dict or list) into `{return_value: node_name}` and can infer the mapping from a `Literal` return type. `input_schema` is inferred from the path callable's first parameter hint.

### Compile

`StateGraph.compile(checkpointer, cache, store, interrupt_before, interrupt_after, debug, name, transformers)`:

1. Calls `ensure_valid_checkpointer`, and if strict msgpack is on, builds a serializer allowlist from all schemas and channels and applies it to the checkpointer.
2. Runs `self.validate(interrupt=...)` (no duplicate edges, no orphan nodes, valid interrupt node names).
3. Computes `output_channels` and `stream_channels` from the schemas, excluding managed values.
4. Applies node defaults to each `StateNodeSpec`.
5. Constructs `CompiledStateGraph` with channels `{**self.channels, **self.managed, START: EphemeralValue(input_schema)}`, `input_channels=START`, and `stream_mode="updates"`.
6. Calls `attach_node(START, None)` and `attach_node(name, spec)` for every node.
7. Calls `attach_edge` for normal and waiting edges, `attach_branch` for every branch.
8. Returns `compiled.validate()`.

### attach_node: the node's wiring

For a regular node `key`:

- A channel `branch:to:<key>` is created: `EphemeralValue(Any, guard=False)`, or `LastValueAfterFinish(Any)` when the node is deferred.
- The `PregelNode` is created with:
  - `triggers=[branch_channel]`,
  - `channels` = the node's input schema fields (or `ROOT` if there is a single input key),
  - `mapper` that coerces the state dict to the schema class (Pydantic model, dataclass, TypedDict),
  - `writers=[ChannelWrite(write_entries)]`, where the two entries are the state updater (`_get_updates`) and the control branch (`_control_branch`),
  - policies copied from the spec,
  - `bound=node.runnable`.
- `_get_updates` accepts a dict, a `Command`, a list mixing `Command`s, or an annotated object; it filters keys to the channels this node may write and raises `InvalidUpdateError` for anything else.
- `_control_branch` turns `Command(goto=...)` into `(branch:to:<node>, None)` writes and `Send` into `(TASKS, send)` writes.

`START` gets a `PregelNode` with `tags=[TAG_HIDDEN]`, `triggers=[START]`, `channels=START`.

### attach_edge: edges are writes

- `(start, end)` with a single start: `start`'s writer gets `ChannelWriteEntry("branch:to:<end>", None)`. `END` writes nothing.
- Fan-in `([a, b], end)`: a channel `join:a+b:end` is created as `NamedBarrierValue(str, {a, b})` (or `NamedBarrierValueAfterFinish` when `end` is deferred). `end` subscribes to it, and each start writes its own name into it. The node runs only when every listed start has written.

### attach_branch: conditional edges

`attach_branch(start, name, branch)` appends a writer to `start`'s `PregelNode`:

- A reader (`ChannelRead.do_read`) is created over the branch input schema, with `fresh=True` so it sees the current step's writes.
- `branch.run(get_writes, reader)` returns a `RunnableCallable` that invokes the path, maps results through `ends`, rejects `START`/unknown destinations, and then either writes the entries immediately or returns a `ChannelWrite` when a value is `PASSTHROUGH`.

### Messages

`graph/message.py` provides:

- `MessagesState`: a `TypedDict` with `messages: Annotated[list[AnyMessage], add_messages]`.
- `MessageGraph`: a graph whose state is a list of messages (it uses `ROOT` as a single channel).
- `add_messages(left, right)`: the reducer. It coerces dicts/strings to messages, assigns ids, merges by id (replace), honours `RemoveMessage` (delete by id) and `REMOVE_ALL_MESSAGES` (reset), and returns the updated list.

The heavy lifting lives in `pregel/_messages.py` (1233 lines): `add_messages` there is optimized with an id index, and the same module hosts `StreamMessagesHandler` and `StreamMessagesHandlerV2` for token streaming, plus `ensure_message_ids`, which stamps ids on input messages before they are stored.

## Key data structures

```text
StateGraph
  nodes        : dict[str, StateNodeSpec]
  edges        : set[tuple[str, str]]
  waiting_edges: set[tuple[tuple[str, ...], str]]
  branches     : defaultdict[str, dict[str, BranchSpec]]
  schemas      : dict[type, dict[str, BaseChannel | ManagedValueSpec]]
  channels     : dict[str, BaseChannel]
  managed      : dict[str, ManagedValueSpec]
  compiled     : bool
  _node_defaults: _NodeDefaults(retry_policy, cache_policy, error_handler, timeout)

StateNodeSpec (dataclass, slots)
  runnable, metadata, input_schema, retry_policy, cache_policy,
  is_error_handler, error_handler_node, ends, defer, timeout, trace_policy

BranchSpec (NamedTuple)
  path: Runnable
  ends: dict[Hashable, str] | None
  input_schema: type | None
```

## Pseudocode

```python
# simplified compile()
def compile(self, checkpointer=None, cache=None, store=None, ...):
    validate_graph_names(self)
    compiled = CompiledStateGraph(
        channels={**self.channels, **self.managed, START: EphemeralValue(input_schema)},
        input_channels=START,
        output_channels=output_channels,
        stream_channels=stream_channels,
        checkpointer=checkpointer,
        ...
    )
    compiled.attach_node(START, None)
    for name, spec in self.nodes.items():
        compiled.attach_node(name, spec)
    for start, end in self.edges:
        compiled.attach_edge(start, end)
    for starts, end in self.waiting_edges:
        compiled.attach_edge(starts, end)
    for start, branches in self.branches.items():
        for name, branch in branches.items():
            compiled.attach_branch(start, name, branch)
    return compiled.validate()
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `input_schema`, `output_schema` | `StateGraph(...)` | Separate read/write shapes. Managed values are rejected in both. |
| `context_schema` | `StateGraph(...)` | Type of the run context passed to nodes as `Runtime.context`. |
| `defer=True` | `add_node` | Node runs after all other work in the run; its trigger channel is `LastValueAfterFinish`. |
| `destinations` | `add_node` | Declares `Command` targets for drawing only. |
| `error_handler=` | `add_node` / `set_node_defaults` | Node-level exception handler. Handler failures fail the run. |
| `retry_policy`, `cache_policy`, `timeout` | `add_node` / `set_node_defaults` | Per-node overrides of graph defaults. |
| `interrupt_before`, `interrupt_after` | `compile(...)` | Node names, or `"*"`, at which the run pauses. |

## How it connects

- §03: every schema field becomes a channel; `add_messages` is a reducer channel.
- §04: `CompiledStateGraph` is a `Pregel`; `attach_*` produce the `PregelNode`s and `ChannelWrite`s the loop schedules.
- §05: the `branch:to:<node>` channels are exactly the triggers `prepare_next_tasks` checks.
- §06: `ChannelWrite` entries become the task `writes` the runner commits.
- §09: `interrupt_before` / `interrupt_after` are enforced by the loop.

## Not confirmed

- `graph/ui.py` is a small state convention for front ends. `push_ui_message` writes a `{"type": "ui", ...}` entry both to the stream writer and to a state key (default `"ui"`); `ui_message_reducer` merges those entries, honouring `remove-ui` tombstones. Whether a given UI renders them is outside this repository.
- The `MessageGraph` class is a thin compatibility wrapper; this guide does not document its deprecated status beyond what the source shows.
