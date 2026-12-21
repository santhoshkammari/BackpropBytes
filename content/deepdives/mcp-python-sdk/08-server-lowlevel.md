# 08. The low-level server: Server, ServerRunner, Connection and ServerSession

> Scope: `src/mcp/server/lowlevel/server.py`, `runner.py`, `session.py`, `connection.py`, `context.py`, `models.py`, `_results.py`, `validation.py`, `_malformed.py`, `caching.py`, `lowlevel/helper_types.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph DRIVER["Drivers (runner.py)"]
        DUAL["serve_dual_era_loop"]
        LOOP["serve_loop"]
        ONE["serve_one (single exchange)"]
        MODERN["modern_on_request / modern_on_notify"]
    end
    subgraph KERNEL["ServerRunner (per connection)"]
        REQ["_on_request"]
        NOT["_on_notify"]
        SER["_serialize"]
        MW["middleware chain"]
    end
    subgraph REGISTRY["Server (lowlevel/server.py)"]
        RH["_request_handlers: method -> HandlerEntry"]
        NH["_notification_handlers"]
        METH["_methods: custom Method declarations"]
        CAP["get_capabilities / create_initialization_options"]
    end
    subgraph STATE["Per-request / per-connection state"]
        CTX["ServerRequestContext"]
        SESS["ServerSession"]
        CONN["Connection"]
        OUT["Outbound (request-scoped or standalone)"]
    end
    DUAL --> KERNEL
    LOOP --> KERNEL
    ONE --> KERNEL
    MODERN --> KERNEL
    REQ --> MW
    NOT --> MW
    MW --> RH
    MW --> NH
    REQ --> SER
    REQ --> CTX
    CTX --> SESS
    SESS --> CONN
    CONN --> OUT
    REGISTRY --> CAP
```

`Server` is the registry you fill at construction. `ServerRunner` is the kernel that turns one dispatched message into a handler call and a wire result. `Connection` and `ServerSession` are what a handler uses to talk back. Drivers (`serve_loop`, `serve_dual_era_loop`, `serve_one`) own the dispatcher loop and the teardown, and a transport picks a driver.

## What this part does

**What goes in:** a `Server` with handlers (`on_call_tool=...`), a pair of streams (or one dispatched request), and `InitializationOptions`.

**What comes out:** for each inbound message, a validated call of the matching handler with a typed context and typed params, and a serialized JSON-RPC result (or a JSON-RPC error with the right code).

**The design idea:** the registry, the kernel, the connection state and the session are four separate objects. `ServerRunner` holds a `Server` directly, but reads `connection.protocol_version` and `connection.outbound` "as facts". That is why one kernel serves stdio, HTTP, in-process and single-exchange paths: only the driver and the `Connection` differ.

## File map

| Path | One line |
|---|---|
| `lowlevel/server.py` | `Server`: handler registry, capabilities, `run`, `streamable_http_app`. |
| `runner.py` | `ServerRunner` kernel and the drivers (`serve_connection`, `serve_loop`, `serve_dual_era_loop`, `serve_one`, `modern_on_request`, `modern_on_notify`). |
| `session.py` | `ServerSession`: per-request proxy for server-to-client requests and notifications. |
| `connection.py` | `Connection`: per-client state, peer info, standalone outbound channel, exit stack. |
| `context.py` | `ServerRequestContext` (what handlers receive), `Context` (the older richer context). |
| `models.py` | `InitializationOptions`. |
| `_results.py` | Cache-hint filling and result validation for custom methods. |
| `validation.py` | Sampling tools capability check and tool_use/tool_result message structure. |
| `_malformed.py` | Recover a request id from a message that failed to parse, so it still gets an error reply. |
| `caching.py` | `CacheHint`, `apply_cache_hint`, `validate_cache_hints`. |
| `lowlevel/helper_types.py` | `Lifespan` type alias. |

## How it works, step by step

### The registry: `Server`

The constructor's keyword arguments are the whole configuration: identity (`name`, `version`, `title`, `description`, `instructions`, `website_url`, `icons`), policy (`cache_hints`, `lifespan`, `get_tool_input_schema`) and handlers (`on_list_tools`, `on_call_tool`, `on_read_resource`, `on_get_prompt`, `on_completion`, ...).

Registration is a table lookup:

```python
_spec_requests = [
    ("ping", types.RequestParams, on_ping),
    ("server/discover", types.RequestParams, self._handle_discover),
    ("prompts/list", types.PaginatedRequestParams, on_list_prompts),
    ("tools/call", types.CallToolRequestParams, on_call_tool),
    ...
]
self._request_handlers.update({m: HandlerEntry(pt, h) for m, pt, h in _spec_requests if h is not None})
```

`HandlerEntry` is `(params_type, handler)`: the params model to validate against and the callable. A method with no handler simply has no entry, and the kernel answers `METHOD_NOT_FOUND`.

Three rules live here:

- `add_request_handler` refuses `initialize`: the handshake is the runner's, and middleware is the way to observe it.
- `add_method(method, handler)` registers a custom `Method` (§01, §13), and on first use inserts the `check_method_result` wrapper at the outermost position, so every custom result is validated and serialized like a core one. Core names are refused: `ValueError("is a core method; use add_request_handler ...")`.
- `middleware` starts as `[OpenTelemetryMiddleware()]`. The OTel middleware is on by default and is a no-op until an exporter is installed.

`get_capabilities` derives `ServerCapabilities` from what is registered: prompts if `prompts/list` is served, resources if `resources/list` is, tools if `tools/list` is, logging if `logging/setLevel` is, completions if `completion/complete` is. With a `protocol_version`, the modern era changes the derivation: `listChanged` flags and `resources.subscribe` come from whether `subscriptions/listen` is served, because at 2026 change notifications only travel on listen streams.

`server_info` is an `Implementation`; `server_info_stamp` returns a fresh deep copy of its wire dump per call, so a stamped response can never alias server state.

### The kernel: `ServerRunner._on_request`

```mermaid
sequenceDiagram
    participant D as Dispatcher
    participant K as ServerRunner
    participant M as Middleware chain
    participant H as Handler
    D->>K: _on_request(dctx, method, params)
    K->>K: extract _meta, build ServerRequestContext
    K->>M: call(ctx)
    M->>K: _inner(ctx)
    K->>K: validate spec params (per version)
    alt method == initialize
        K->>K: _handle_initialize, serialize
    else normal
        K->>K: lookup HandlerEntry (else METHOD_NOT_FOUND)
        K->>K: init gate (else INVALID_PARAMS)
        K->>H: handler(ctx, typed_params)
        H-->>K: result or ErrorData
        K->>K: _serialize(result)
    end
    M-->>K: wire dict
    K->>K: on initialize success: commit negotiation
    K-->>D: result dict
```

Details that matter:

- **Validation before lookup.** For spec methods, `validate_client_request(method, version, params)` runs first, so malformed params are `INVALID_PARAMS` even if no handler exists. A method with no handler is `METHOD_NOT_FOUND` regardless of initialization state, because clients probe before the handshake and key off `-32601`.
- **The init gate.** After a handler exists, a request other than `ping` before initialization is `INVALID_PARAMS` with `data=""` (a pinned compatibility behavior).
- **`initialize` runs inline.** The dispatcher parks the read loop for it (`inline_methods={"initialize"}`), so a handler on that path must never await the peer; doing so deadlocks.
- **Absent params validate as `{}`.** The handler always receives a model, never `None`; required fields still reject.
- **`ErrorData` returns are raised.** If a handler returns `ErrorData`, the kernel raises `MCPError.from_error_data` inside the chain so middleware sees the failure.
- **Commit on success only.** After the middleware chain returns for `initialize`, `_negotiate_initialize` validates the params and picks the version: the client's if it is a known handshake version, else `LATEST_HANDSHAKE_VERSION`. A middleware veto leaves no state behind.

`_on_notify` is the same shape without a reply: validate the spec notification surface (unknown-at-this-version is debug-dropped, malformed is warned and dropped), set `connection.initialized` on `notifications/initialized`, apply the init gate, look up the handler, validate and call. Exceptions are logged and contained so a crashing handler cannot cancel the dispatcher's task group.

### Serialization: `_serialize`

One pass owns the response envelope:

1. Fill cache hints the handler left unset (`with_cache_hint`), per field.
2. For core spec methods, validate against the per-version result surface and sieve out fields that version does not define (`serialize_server_result`). A `ValidationError` here is a server bug: log it and answer `INTERNAL_ERROR` ("Handler returned an invalid result"), without echoing the body.
3. On modern connections, ensure `resultType` is present (`"complete"` if nothing more specific).
4. On modern connections, stamp `_meta["io.modelcontextprotocol/serverInfo"]` unless the handler already set one.

An extension's claimed `resultType` is not sieved by the core surface: the extension owns that shape.

### `ServerSession`: talking back

Handlers reach the client through `ctx.session`. `ServerSession` is built per inbound request and holds two `Outbound` channels:

- **Request-scoped** (`dctx`): on Streamable HTTP, the originating POST's response stream. Progress, log entries and notifications related to this request ride it.
- **Standalone** (`connection.outbound`): the SSE GET stream in HTTP, or the duplex stream in stdio.

The public methods select by `related_request_id`: present means request-scoped, absent means standalone. They are typed wrappers over `send_request` / `send_notification`: `create_message` (sampling), `list_roots`, `elicit_form`, `elicit_url`, `send_ping`, `report_progress`, `send_log_message`, `send_resource_updated`, `send_tool_list_changed`, and so on. `send_request` validates the peer's result against the version's surface and the expected `result_type`.

`check_client_capability(ClientCapabilities(...))` checks sub-capabilities at any depth: a client that declared `elicitation` without modes is treated as form-only (the pre-modes meaning), and asking about `elicitation` without a mode matches either mode.

`send_log_message` shows the era split: at 2026, log delivery is a per-request opt-in. `allowed_log_levels(protocol_version, meta)` reads the reserved `io.modelcontextprotocol/logLevel` key from the request's `_meta`, and nothing is sent without it; at handshake versions every level is allowed and `logging/setLevel` semantics apply.

### `Connection`: per-client state

`Connection` is always present on the context, even stateless. Fields: `outbound`, `session_id`, `client_capabilities`, `protocol_version`, `initialized` (an `anyio.Event`), `state` (scratch dict), `exit_stack` (per-connection teardown).

Two factories:

- `Connection.for_loop(outbound, session_id=..., protocol_version_hint=...)`: the handshake path. Not born-ready; `initialized` is set when `notifications/initialized` arrives; the version starts from the hint or `LATEST_HANDSHAKE_VERSION` and is overwritten when the handshake commits.
- `Connection.from_envelope(version, client_info, capabilities, outbound=...)`: the modern single-exchange path. Born ready (`initialized` set), capabilities parsed leniently (a mis-shaped value is "not supplied"), and `client_params` synthesized only when both info and capabilities are present.

The outbound channel can be real, notify-only (`NotifyOnlyOutbound`: notifications ride the pipe, requests raise `NoBackChannelError`, and change notifications are dropped because at 2026 they belong on listen streams), or absent (`_NoChannelOutbound`). `has_standalone_channel` is a fact about the channel, not a permission: a modern duplex connection has a channel but still cannot send requests.

`initialize_accepted` is derived, never stored: `client_params is not None or initialized.is_set()`.

### Drivers and era routing

`serve_dual_era_loop` is the interesting one. A single duplex connection can be opened by either era of client, and the first request decides:

```mermaid
flowchart TD
    START["serve_dual_era_loop enters"] --> PEEK["_replay_from_opening_request: read until the first JSONRPCRequest"]
    PEEK --> KEEP["keep up to 8 earlier frames, with sender contexts"]
    KEEP --> DECIDE{"opening.method != initialize and params._meta has protocolVersion?"}
    DECIDE -->|yes| MODERN["_serve_modern_stream"]
    DECIDE -->|no| LEGACY["_serve_legacy_stream"]
    MODERN --> MLOOP["per request: classify envelope, Connection.from_envelope, serve_one"]
    LEGACY --> LLOOP["JSONRPCDispatcher with initialize inline, ServerRunner, init gate"]
    MLOOP --> REFUSE1["initialize later: UNSUPPORTED_PROTOCOL_VERSION"]
    LLOOP --> REFUSE2["enveloped request later: INVALID_REQUEST"]
```

The deciding frame is replayed into the chosen loop together with everything the client sent before it. A modern envelope on `initialize` does not count: `initialize` does not exist at 2026 versions. A later claim from the other era is refused with a specific error.

`serve_loop` is the handshake-only loop used by the Streamable HTTP session manager (which owns its own lifespan). `serve_connection` is the common core: build the runner, run the dispatcher, unwind the connection exit stack shielded. `serve_one` handles one request for the single-exchange HTTP path. `modern_on_request` / `modern_on_notify` are the in-process modern callbacks for a `DirectDispatcher` peer pair.

`aclose_shielded` bounds cleanup: 5 seconds, shielded, exceptions logged and swallowed, so a hung cleanup callback cannot wedge shutdown or mask the driver's own error.

### Malformed messages

`_malformed.py` exists so a message that fails JSON-RPC validation still gets an answer when it was a request. It re-decodes the raw text with the stdlib parser (which tolerates lone surrogates and deeper nesting than pydantic), decides whether the shape was a request (an id plus a method; a `notifications/*` method with a placeholder id is still a notification), and recovers a valid id. The reply is `PARSE_ERROR` for invalid JSON and `INVALID_REQUEST` for a valid JSON-RPC shape with bad fields.

### Validation helpers

`validation.py` holds two checks used before server-to-client requests: `validate_sampling_tools` (tools or tool_choice require `sampling.tools`) and `validate_tool_use_result_messages` (a tool_result message must contain only tool_result blocks, must follow a tool_use message, and its ids must match).

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `Server` | `lowlevel/server.py` | `name`, `version`, `lifespan`, `cache_hints`, `middleware`, `_request_handlers`, `_notification_handlers`, `_methods`, `extensions` | The handler registry. |
| `HandlerEntry` | `lowlevel/server.py` | `params_type`, `handler` | One registered handler. |
| `ServerRunner` | `runner.py` | `server`, `connection`, `lifespan_state`, `init_options` | Per-connection kernel. |
| `Connection` | `connection.py` | `outbound`, `session_id`, `client_capabilities`, `protocol_version`, `initialized`, `state`, `exit_stack` | Per-client state. |
| `ServerSession` | `session.py` | `_request_outbound`, `_connection`, `_allowed_log_levels`, `_layers` | Server-to-client proxy. |
| `ServerRequestContext` | `context.py` | `session`, `lifespan_context`, `protocol_version`, `method`, `params`, `request_id`, `meta`, `request`, `close_sse_stream` | What a handler receives. |
| `InitializationOptions` | `models.py` | `server_name`, `server_version`, capabilities, instructions, icons | The `initialize` result payload. |
| `CacheHint` | `caching.py` | `ttl_ms`, `scope` | SEP-2549 freshness hint per method. |

## Pseudocode

`ServerRunner._on_request`, simplified:

```python
async def _on_request(dctx, method, params):
    meta = extract_meta(params)
    ctx = make_context(dctx, method, params, meta)
    async def inner(ctx):
        method, params = ctx.method, ctx.params
        if method in SPEC_CLIENT_METHODS:
            validate_client_request(method, version, params)   # or METHOD_NOT_FOUND
        if method == "initialize":
            return serialize(method, version, handle_initialize(params))
        entry = server.get_request_handler(method)
        if entry is None: raise MCPError(METHOD_NOT_FOUND)
        if not connection.initialize_accepted and method not in {"ping"}:
            raise MCPError(INVALID_PARAMS, "Received request before initialization was complete", data="")
        typed = entry.params_type.model_validate(params or {}, by_name=False)
        result = await wrap(entry.handler)(ctx, typed)
        if isinstance(result, ErrorData): raise MCPError.from_error_data(result)
        return serialize(method, version, result)
    result = dump_result(await compose_middleware(inner)(ctx))
    if method == "initialize":
        connection.client_params, connection.protocol_version = negotiate(params)
    return result
```

Era routing:

```python
async with replay_from_opening_request(read_stream) as (opening, replayed):
    opens_modern = opening is not None and opening.method != "initialize" and has_modern_envelope(opening.params)
    if opens_modern: await serve_modern_stream(server, replayed, write_stream, ...)
    else:            await serve_legacy_stream(server, replayed, write_stream, ...)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `on_*` handlers | `Server(...)` | Which methods the server answers; capabilities derive from them. |
| `lifespan` | `Server(...)` | Startup/shutdown context; its value is `ctx.lifespan_context`. |
| `cache_hints` | `Server(...)` | Default `ttlMs` / `cacheScope` per cacheable method; handler-set fields win. |
| `get_tool_input_schema` | `Server(...)` | Validate `Mcp-Param-*` headers without running `tools/list`. |
| `middleware` | `Server.middleware` | Context-tier chain around every inbound message, outermost first. |
| `version`, `title`, `description`, `instructions`, `website_url`, `icons` | `Server(...)` | Identity sent to the client. |
| `raise_exceptions` | `Server.run(...)` | Raise handler exceptions (testing) instead of answering a generic error. |
| `notification_options` | `create_initialization_options(...)` | `listChanged` flags for handshake-era capabilities. |
| `experimental_capabilities`, `extensions` | `create_initialization_options(...)` | Extra capability maps. |
| `json_response`, `stateless_http`, `event_store`, `max_sessions`, ... | `streamable_http_app(...)` | HTTP transport options (see §10). |

## How it connects

- **To §03:** the dispatcher (`JSONRPCDispatcher`) calls `runner.on_request` / `on_notify`; the runner is the typed layer above it, and `DirectDispatcher` uses `modern_on_request` / `modern_on_notify`.
- **To §09:** `MCPServer` owns a low-level `Server` (`_lowlevel_server`) and registers wrapped handlers on it; everything here is its foundation.
- **To §10:** transports (`stdio_server`, SSE, Streamable HTTP manager) create the streams and pick a driver; the session manager calls `serve_loop` per connection.
- **To §11:** extension lifespans arrive as `_extension_states` on the request context.
- **To §02:** `HandlerEntry.params_type` and the per-version surfaces come from `mcp-types`.

## Not confirmed

- `Context` (in `context.py`) is documented as not currently constructed by `ServerRunner`, which hands out `ServerRequestContext`. I did not trace every remaining user of `Context`.
- I read the drivers and kernel closely but did not run the server's test suite; the era-routing description is from the code and its docstrings.
