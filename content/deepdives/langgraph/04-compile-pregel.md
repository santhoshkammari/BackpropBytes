# 04. Compiling a graph into Pregel

> Scope: `libs/langgraph/langgraph/pregel/main.py` (the `Pregel` class and `NodeBuilder`), `_read.py` (`PregelNode`, `ChannelRead`), `_validate.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    SG["StateGraph<br/>nodes, edges, branches, schemas"] -->|".compile(checkpointer, cache, store, ...)"| CSG["CompiledStateGraph<br/>(subclass of Pregel)"]
    CSG --> P1["Pregel.__init__<br/>nodes: PregelNode<br/>channels + TASKS<br/>input / output / stream channels"]
    P1 --> P2["validate()<br/>validate_graph + validate_keys"]
    P2 --> P3["ready to run<br/>stream() / invoke() / update_state()"]
    NB["NodeBuilder<br/>subscribe_to, do, write_to, ..."] -->|".build()"| PN["PregelNode"]
    PN --> P1
```

## What this part does

This is the hand-off from the declarative builder to the runtime. `StateGraph.compile()` returns a `CompiledStateGraph`, which is a `Pregel`: the same object that owns the channels, the nodes and the run methods. Everything the runtime does later (§05 to §10) reads from this one object.

`Pregel` is deliberately generic. `StateGraph` is a convenience layer on top of it; the functional API (§11) and the remote graph (§13) speak the same protocol (`PregelProtocol` in `pregel/protocol.py`).

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/main.py` | 4638 | `NodeBuilder` (fluent node builder) and `Pregel`: constructor, validation, `get_graph`, state methods (`get_state`, `update_state`, `get_state_history`), `stream`/`astream`, `stream_events`, `invoke`/`ainvoke`, `clear_cache`. |
| `pregel/_read.py` | 303 | `PregelNode` (the container for one node's runtime wiring), `ChannelRead` (reads state from `CONFIG_KEY_READ`), `DEFAULT_BOUND`. |
| `pregel/protocol.py` | 287 | `PregelProtocol`: the interface `Pregel`, `RemoteGraph` and subgraph callers share. |
| `pregel/_validate.py` | 120 | `validate_graph` (channels, nodes, subscriptions, interrupt names) and `validate_keys` (input/output channels). |
| `pregel/_draw.py` | 298 | `draw_graph`: turns nodes and channels into a Mermaid/Graph drawing. |
| `pregel/types.py` | 38 | Small shared types for the pregel package. |

## How it works, step by step

### PregelNode: what a node is at runtime

A `PregelNode` is not a runnable the graph invokes. It is a container that the loop turns into a `PregelExecutableTask`:

```text
PregelNode
  channels   : str | list[str]     channels passed as input
  triggers   : list[str]          run when any of these is written
  mapper     : Callable | None    transform input before bound
  writers    : list[Runnable]     run after bound; write results to channels
  bound      : Runnable           the node's actual logic
  retry_policy, cache_policy, timeout, tags, metadata
```

`channels` being a string means "invoke `bound` with that one channel's value"; a list means "invoke it with a dict of those channels". `triggers` is the subscription set: the scheduler runs the node when one of them changed.

`ChannelRead` is the companion runnable that reads channels at run time through `CONFIG_KEY_READ`. Branches use it (see §02): a conditional edge is a runnable that receives the state and returns a `ChannelWrite`.

### NodeBuilder

`StateGraph.attach_node` builds nodes through `NodeBuilder`, a fluent wrapper with `subscribe_only`, `subscribe_to`, `read_from`, `do`, `write_to`, `meta`, `add_retry_policies`, `add_cache_policy`, `set_timeout`, and `build()`. `build()` returns the `PregelNode`. `Pregel.__init__` calls `.build()` on any entry that is still a `NodeBuilder`:

```python
self.nodes = {k: v.build() if isinstance(v, NodeBuilder) else v for k, v in nodes.items()}
```

### Pregel.__init__

The constructor takes keyword-only arguments:

```text
nodes, channels, auto_validate, stream_mode, stream_eager,
output_channels, stream_channels, interrupt_after_nodes, interrupt_before_nodes,
input_channels, step_timeout, debug, checkpointer, store, cache, retry_policy,
cache_policy, context_schema, config, trigger_to_nodes, node_error_handler_map,
name, stream_transformers
```

It then:

1. Calls `ensure_valid_checkpointer(checkpointer)` (`None`, `True`, `False` or a `BaseCheckpointSaver`).
2. Reserves the `__pregel_tasks` channel: it must be a `Topic` of `Send`, and it is created if absent. This is where `Send` packets land.
3. Stores every knob on the instance (`stream_mode` defaults to `"values"`, `name` to `"LangGraph"`, `debug` to `langchain_core`'s global debug).
4. Calls `self.validate()` unless `auto_validate=False`.

`trigger_to_nodes` is the reverse index channel → nodes, computed by the builder; §05 uses it to decide whether a step can still trigger anything.

### validate

`Pregel.validate()` runs `validate_timeout_supported` per node, then `validate_graph`, then `validate_keys` on input and output channels. `validate_graph` enforces:

- no channel, managed value or node uses a reserved name,
- every node is a `PregelNode` or `NodeBuilder`,
- every channel a node reads or is triggered by exists,
- every interrupt target names a real node.

`CompiledStateGraph.compile()` ends with `compiled.validate()`, so a bad graph fails at compile time, not at the first run.

### The run surface

`Pregel` owns the public run methods that `CompiledStateGraph` inherits:

- `invoke` / `ainvoke` → run `stream` and return the final value.
- `stream` / `astream` → the execution loop (§05, §10).
- `stream_events` / `astream_events` → the v3 streaming pipeline over `stream` (§10).
- `get_state`, `get_state_history`, `update_state`, `bulk_update_state` → checkpoint reads and forked writes (§08).
- `get_graph`, `get_subgraphs` → drawing and introspection.
- `clear_cache` → wipe the node cache, optionally per node.

## Key data structures

```text
Pregel
  nodes                : dict[str, PregelNode]
  channels             : dict[str, BaseChannel | ManagedValueSpec]   (+ __pregel_tasks)
  input_channels       : str | Sequence[str]
  output_channels      : str | Sequence[str]
  stream_channels      : str | Sequence[str] | None
  stream_mode          : StreamMode            (default "values")
  stream_eager         : bool
  interrupt_before_nodes / interrupt_after_nodes : All | Sequence[str]
  checkpointer         : Checkpointer          (None | True | False | BaseCheckpointSaver)
  store, cache         : BaseStore | None, BaseCache | None
  retry_policy         : Sequence[RetryPolicy]
  cache_policy         : CachePolicy | None
  context_schema       : type | None
  config               : RunnableConfig | None
  trigger_to_nodes     : Mapping[str, Sequence[str]]
  node_error_handler_map : Mapping[str, str]
  name                 : str
  stream_transformers  : tuple[Callable[[tuple[str, ...]], Any], ...]
  step_timeout         : float | None
  debug                : bool
```

## Pseudocode

```python
# the whole hand-off, simplified
class StateGraph:
    def compile(self, checkpointer=None, cache=None, store=None, ...):
        self.validate(interrupt=(interrupt_before, interrupt_after))
        compiled = CompiledStateGraph(
            channels={**self.channels, **self.managed, START: EphemeralValue(self.input_schema)},
            nodes={},
            input_channels=START,
            output_channels=output_channels,
            stream_channels=stream_channels,
            checkpointer=checkpointer,
            cache=cache,
            store=store,
            interrupt_before_nodes=interrupt_before,
            interrupt_after_nodes=interrupt_after,
            debug=debug,
            name=name or "LangGraph",
            context_schema=self.context_schema,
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


class Pregel:
    def __init__(self, *, nodes, channels, input_channels, output_channels, ...):
        self.nodes = {k: v.build() if isinstance(v, NodeBuilder) else v for k, v in nodes.items()}
        self.channels = channels or {}
        self.channels[TASKS] = Topic(Send, accumulate=False)   # reserved
        ...
        if auto_validate:
            self.validate()
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `auto_validate` | `Pregel(...)` | Skip `validate()` when constructing many variants. |
| `stream_mode` | `Pregel(...)` / `stream(...)` | Default stream mode; `StateGraph` compiles with `"updates"`. |
| `stream_eager` | `Pregel(...)` | Emit stream parts as soon as they exist instead of at step boundaries. |
| `input_channels`, `output_channels`, `stream_channels` | `Pregel(...)` | Which channels are read for input, printed as output, and streamed. |
| `trigger_to_nodes` | `Pregel(...)` | Reverse index used by `apply_writes` to decide whether to finish. |
| `node_error_handler_map` | `Pregel(...)` | Node name → error-handler node name. |
| `stream_transformers` | `Pregel(...)` | Extra transformers for the v3 stream pipeline (§10). |
| `step_timeout` | `Pregel(...)` | Wall-clock cap on one superstep. |

## How it connects

- §02: `attach_node` / `attach_edge` / `attach_branch` are what fill in `nodes` and `channels`.
- §03: `channels` is the dict of channel instances this object owns.
- §05: `Pregel.stream` builds a `PregelLoop` over this object; the loop reads `nodes`, `channels`, `input_channels`, `trigger_to_nodes`.
- §08: `checkpointer` and `context_schema` reach the loop and the savers.
- §11: `@entrypoint` compiles to a `Pregel` directly, bypassing `StateGraph`.
- §13: `RemoteGraph` implements the same `PregelProtocol` over HTTP.

## Not confirmed

- `PregelProtocol` has 287 lines and several async/sync pairs; this guide only relies on the methods named above.
- `_draw.py` output was not checked against a rendered graph.
