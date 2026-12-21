# 03. The dispatch engine

> Scope: `src/mcp/shared/dispatcher.py`, `jsonrpc_dispatcher.py`, `direct_dispatcher.py`, `message.py`, `peer.py`, `inbound.py`, `context.py`, `_middleware.py`, `_request_clock.py`, `_otel.py`, `_stream_protocols.py`, `_compat.py`, `_per_request_error.py`, `_error_metadata.py`, `transport_context.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph ABOVE["MCP type layer (knows methods and models)"]
        CS["ClientSession (client/session.py)"]
        CONN["Connection (server/connection.py)"]
    end
    subgraph MIDDLE["Dispatcher layer (opaque method strings + dicts)"]
        JD["JSONRPCDispatcher"]
        DD["DirectDispatcher"]
        DCTX["DispatchContext (per inbound message)"]
    end
    subgraph BELOW["Transport layer (frames bytes or delivers in process)"]
        ST["stdio streams"]
        HTTP["Streamable HTTP streams"]
        MEM["in-memory pair"]
    end
    CS --> JD
    CONN --> JD
    JD --> DCTX
    JD --> ST
    JD --> HTTP
    DD --> MEM
    CS --> DD
    CONN --> DD
```

The dispatcher is the waist of the SDK. Everything above it speaks MCP: typed requests, results, capabilities. Everything below it speaks some wire: JSON-RPC over a stream pair, or a direct in-process call. In the middle sits a small, deliberately dumb contract: send a method name plus a params dict, receive a result dict or an error, and run a receive loop that hands inbound messages to handlers.

This cut is the layer itself, not the client or the server that use it. It answers four questions: how an outbound request finds its response, how an inbound request is run and answered, how cancellation and timeouts travel, and how the same code serves both the wire and an in-memory pair.

## What this part does

**What goes in:** a duplex pair of streams carrying `SessionMessage` objects (for the JSON-RPC path), or two dispatcher objects wired to each other (for the direct path). A `SessionMessage` is a JSON-RPC message plus transport metadata: `SessionMessage(message=..., metadata=...)`.

**What comes out:** two things at once.

1. An *outbound API*: `await dispatcher.send_raw_request(method, params, opts)` returns a raw result dict, and `await dispatcher.notify(method, params, opts)` sends a fire-and-forget notification.
2. An *inbound pump*: `await dispatcher.run(on_request, on_notify, on_notify_intercept)`. For each inbound request it calls `on_request(ctx, method, params)` in its own task and writes the returned dict back as the response. For each inbound notification it calls `on_notify(ctx, method, params)`.

Why the layer exists: the MCP layer should not care whether the peer is a subprocess, an HTTP server, or an object in the same Python process. It should also not re-implement request-id matching, task isolation, cancellation and error mapping for each transport. The dispatcher owns exactly those, once.

A second design idea is visible in the file names: the dispatcher is *not MCP-aware*. Methods are plain strings, params and results are `dict[str, Any]`. The MCP models are applied above it, in `ClientSession` and `Connection`. Below it, `JSONRPCDispatcher` speaks the `SessionMessage` stream contract that every transport already implements. That is why one dispatcher class serves client and server, stdio and HTTP.

## File map

| Path | What it does |
|---|---|
| `shared/dispatcher.py` | The contracts: `Outbound`, `DispatchContext`, `Dispatcher`, `CallOptions`, `OnRequest`, `OnNotify`, `OnNotifyIntercept`, id helpers `as_request_id` / `coerce_request_id`, `run_notify_intercept`. |
| `shared/jsonrpc_dispatcher.py` | `JSONRPCDispatcher`: the production implementation over `SessionMessage` read/write streams. Correlation tables, receive loop, cancellation, progress, error boundary. |
| `shared/direct_dispatcher.py` | `DirectDispatcher` and `create_direct_dispatcher_pair()`: the in-memory implementation with no JSON-RPC framing. |
| `shared/message.py` | `SessionMessage`, `ClientMessageMetadata`, `ServerMessageMetadata`, `MessageMetadata`. The metadata that rides beside a wire message but never crosses it. |
| `shared/peer.py` | `ClientPeer`: typed sugar (`sample`, `elicit_form`, `elicit_url`, `list_roots`, `ping`) over any `Outbound`, plus `dump_params()`. |
| `shared/inbound.py` | Modern-protocol request classification ladder, `Mcp-Param-*` header codec and validation, `ERROR_CODE_HTTP_STATUS`. Pure functions, no I/O. |
| `shared/context.py` | `BaseContext`: the small context shared by client and server handlers (`transport`, `cancel_requested`, `can_send_request`, `meta`, `send_raw_request`, `notify`, `report_progress`). |
| `shared/_middleware.py` | `MCPMessage`, `SendMiddleware`, `send_through()`, `run_filters()`, `dump_payload()`, `meta_of()`, progress helpers. |
| `shared/_request_clock.py` | `RequestClock` and `waiting_on_a_person()`: a timeout that stops while the request waits on a human. |
| `shared/_otel.py` | OpenTelemetry spans for sends, trace-context injection and extraction, tool-error recording. |
| `shared/_stream_protocols.py` | `ReadStream` / `WriteStream` protocols satisfied by anyio memory streams and the context-aware wrappers. |
| `shared/_compat.py` | `resync_tracer()`: a CPython 3.11 coverage-tracing workaround after a cancelled task-group join. |
| `shared/_per_request_error.py` | `PerRequestError` and `ungroup_per_request_error`: errors that fail one request without closing the transport. |
| `shared/_error_metadata.py` | `ErrorMetadata`: how a transport tells the dispatcher which exception a failed request raises. |
| `shared/transport_context.py` | `TransportContext`: immutable per-message transport facts (`kind`, `can_send_request`, `headers`). |

## How it works, step by step

### The contract: Outbound, DispatchContext, Dispatcher

`Outbound` is the smallest interface: `send_raw_request(method, params, opts)` and `notify(method, params, opts)`. Both `Dispatcher` and `DispatchContext` extend it. That is the whole trick behind the back-channel: a handler receives a `DispatchContext`, which is an `Outbound` aimed back at the peer that sent the request.

`DispatchContext` adds per-request facts:

| Member | Meaning |
|---|---|
| `transport` | A `TransportContext` (or subclass): `kind`, `can_send_request`, `headers`. |
| `can_send_request` | Whether a server-initiated request can reach the peer *right now*. False on a closed context, and on transports with no back-channel. |
| `request_id` | The inbound request's wire id, or `None` for a notification. |
| `message_metadata` | The transport metadata of the inbound message, passed through verbatim. |
| `cancel_requested` | An `anyio.Event` set when the peer sends `notifications/cancelled`. |
| `progress(...)` | Send a progress notification, if the peer supplied a progress token. |

`Dispatcher` adds the lifecycle method `run(on_request, on_notify, on_notify_intercept=None, *, task_status)`. The docstring is explicit that each inbound request goes to `on_request` in its own task, and that implementations *must* offer every inbound notification to `on_notify_intercept` synchronously, in receive order, before `on_notify` sees it. The client's `subscriptions/listen` demultiplexer depends on that ordering guarantee.

`CallOptions` is a `TypedDict` of per-call knobs: `request_id` (use a caller-chosen id), `timeout`, `cancel_on_abandon`, `on_progress`, `resumption_token`, `on_resumption_token`, `headers`, and `_span` (an already-open OpenTelemetry span). Dispatchers ignore keys they do not understand, so a new option is backward compatible.

### Request-id correlation

JSON-RPC ids may be strings or integers. Peers are not consistent: a server may echo `"7"` for a request sent as `7`. Two helpers define the shared correlation domain:

- `as_request_id(value)` narrows an untyped wire value to `str | int`, and rejects `bool` (because `True == 1` would alias request id 1).
- `coerce_request_id(request_id)` turns a string that parses as an integer into the integer. So `"7"` and `7` are one id for matching, while the wire keeps the verbatim value.

`JSONRPCDispatcher` keeps `_pending: dict[RequestId, _Pending]` for outbound requests and `_in_flight: dict[RequestId, _InFlight]` for inbound ones. Both are keyed by the coerced id. A duplicate inbound id blind-overwrites the older entry (the code comments call this v1/TypeScript parity and a possible future fix).

### The outbound path in JSONRPCDispatcher

`send_raw_request` is the most careful method in the file. In order:

1. Post-close sends raise `ConnectionClosedError`; calls before `run()` raise `RuntimeError`.
2. Choose an id. A caller-supplied `opts["request_id"]` is used verbatim on the wire but coerced for the pending key; if it is already in flight, raise `ValueError`. Otherwise mint the next integer, skipping occupied keys.
3. If `on_progress` is set, put `progressToken = request_id` into `params._meta`. Using the request id as the token lets a progress notification find its callback through `_pending[token]` with no second table.
4. Create a one-slot memory stream pair and register `_Pending(send, receive, on_progress)`.
5. Build the outbound metadata with `_plan_outbound`: `related_request_id` (set when a handler sends a request mid-request) wins over resumption hints; resumption hints disable the courtesy cancel; plain headers become `ClientMessageMetadata`.
6. Open an OpenTelemetry span (`send_span`), inject W3C trace context into `_meta`, build the `JSONRPCRequest`, and write it. An empty params dict is left unset, because `exclude_unset=True` would otherwise serialize `"params": null`, which JSON-RPC 2.0 forbids.
7. Start the `RequestClock`, then await the waiter. The clock starts *after* the write, so the timeout measures the peer, not the local send.
8. On timeout: send a courtesy `notifications/cancelled` (unshielded, bounded to 5 s) and raise `RequestTimeoutError`.
9. On caller cancellation: send the same courtesy cancel, shielded and bounded, then re-raise.
10. In `finally`, remove the pending entry and close both stream ends, so a late response is dropped, not leaked.
11. A `_Failure` outcome is raised as its `error_type.from_error_data(...)`, chained to the cause when there is one.

The `_CLOSED_OUTCOME` sentinel is matched by identity on purpose: a peer could send the same error code, but only the dispatcher itself can put that exact object into a waiter.

```mermaid
sequenceDiagram
    participant U as Caller (ClientSession)
    participant D as JSONRPCDispatcher
    participant T as Transport
    participant P as Peer
    U->>D: send_raw_request(method, params)
    D->>D: choose id, register _Pending, inject progressToken
    D->>T: write JSONRPCRequest
    T->>P: frames
    P-->>T: JSONRPCResponse(id)
    T->>D: read-stream item
    D->>D: _resolve_pending(id, result)
    D-->>U: result dict
    P->>T: JSONRPCRequest (inbound)
    T->>D: read-stream item
    D->>D: spawn _handle_request
    D->>U: on_request(ctx, method, params)
    U-->>D: result
    D->>T: write JSONRPCResponse
```

### The receive loop and inbound requests

`run()` opens the write stream, then a task group, then the read stream. It marks itself running, calls `task_status.started()` (so a caller can `await tg.start(dispatcher.run, ...)`), and iterates the read stream.

Each item goes to `_dispatch`:

| Inbound item | What happens |
|---|---|
| `Exception` | Debug-logged and dropped, or handed to `on_stream_exception` if the session bound one. |
| `JSONRPCRequest` | `_dispatch_request`: build a context, register it in `_in_flight`, spawn `_handle_request`. |
| `JSONRPCNotification` | `_dispatch_notification`: intercept cancel/progress, run the caller's intercept, then spawn `on_notify`. |
| `JSONRPCResponse` | `_resolve_pending(id, result)`. |
| `JSONRPCError` | `_resolve_pending(id, _Failure(error, error_type, cause))`; the error type comes from `ErrorMetadata` when the transport attached it. |

`inline_methods` is a set of methods that must run *in order* with the read loop: the request is spawned (so its contextvars apply) but the loop parks on an event until the handler returns. `initialize` is the motivating case: the next message may depend on the handshake answer. The docstring warns that an inline handler which awaits the peer would deadlock the parked loop.

On EOF the loop flips `_running`/`_closed`, wakes every pending waiter with `CONNECTION_CLOSED` (`_fan_out_closed`), and the task group cancels in-flight handlers. The `finally` repeats the fan-out, because a cancel or crash can skip the inline path; the method is idempotent.

### Answering, cancelling and settling

`_handle_request` is the single exception-to-wire boundary.

- It runs `on_request` inside a per-request `anyio.CancelScope`.
- In a `finally` it closes the dispatch context and removes its own `_in_flight` entry, with an identity check so a duplicate id's newer entry is not evicted.
- If the peer has not cancelled, it writes the result.
- An `MCPError` writes its own `ErrorData`. A pydantic `ValidationError` becomes `INVALID_PARAMS` with empty `data` (no pydantic text on the wire). Any other exception is logged and becomes `INTERNAL_ERROR`, `"Internal server error"`. When `raise_handler_exceptions` is on (the client session turns it on), the text is sent instead with code 0, and the exception is re-raised after settling.
- If the peer cancelled, the request is **never answered**. The spec says a cancelled request must get no further messages. `_settle_unanswered` then runs the transport's `on_request_unanswered` hook, because a transport's wire may still need an end-of-request signal.
- On dispatcher shutdown, a cancelled handler still gets one `CONNECTION_CLOSED` error response, written shielded with a 1-second bound so a wedged transport cannot hold session close.

Cancellation has two modes. `peer_cancel_mode="interrupt"` (default) cancels the handler's scope. `"signal"` only sets `ctx.cancel_requested` and lets the handler finish; either way the answer is dropped. The inbound `notifications/cancelled` also still reaches `on_notify` afterwards, so user code can observe it.

### Progress and the request clock

Inbound progress notifications are matched against `_pending` by `progressToken`, converted to floats (booleans rejected), and delivered through a shielded wrapper so a user callback exception cannot cancel the dispatcher task group.

Timeouts are subtler than they look. `RequestClock` keeps a *budget* of seconds that is spent only while the clock runs. `waiting_on_a_person()` pauses it: when a tool asks the user a question, the timeout should not count that human time. The clock lives in a `ContextVar`, so deep code can find the clock of the request it serves. The HTTP transports run each outgoing message in its sender's context, which is how the contextvar travels.

### Errors that do not close the connection

`PerRequestError` marks an exception as belonging to one request: a transport that catches it passes it to the caller unchanged and stays open. `ungroup_per_request_error` unwraps an `ExceptionGroup` holding exactly one such error, so a plain `except` catches it. `send_span` also handles this: it records the error on the span without letting the span record the cause, which might contain a secret.

### The direct dispatcher

`DirectDispatcher` is the same contract without streams. `create_direct_dispatcher_pair()` builds two instances, each pointing at the other. `send_raw_request` on one side simply awaits the peer's registered `on_request`. `run()` marks the side ready and parks on a close event. Notifications before `run()` wait for readiness; after close they are dropped silently, matching the JSON-RPC path.

It keeps the same observable behavior where it matters: caller-supplied id collisions, timeout (`anyio.fail_after` around the call), `RequestTimeoutError` on expiry, and handler exceptions mapped to `MCPError` (`INVALID_PARAMS` for validation errors, `INTERNAL_ERROR` otherwise). Its `raise_handler_exceptions=True` default chains the original exception as `__cause__`, because this path exists for in-process debugging and tests. Passing `False` sanitizes it to match the wire path.

### Typed sugar: ClientPeer

`ClientPeer` wraps any `Outbound` and offers the server-to-client methods as typed calls: `sample()`, `elicit_form()`, `elicit_url()`, `list_roots()`, `ping()`. It does no capability gating; it builds params, calls `send_raw_request`, and validates the result into the right model. `dump_params(model, meta)` serializes with wire aliases and merges extra `_meta` entries, with the extra entries winning. The sampling and roots methods are marked deprecated as of protocol revision 2026-07-28 (SEP-2577).

### The inbound classification ladder

`shared/inbound.py` is pure logic shared by HTTP transports and the server: given a decoded JSON-RPC body and headers, decide whether a *modern* (2026-era) request is acceptable, and if not, which JSON-RPC error to return.

Three rungs, first failure wins:

1. `params._meta` must be an object carrying the protocol version and client capabilities keys. Missing keys give `INVALID_PARAMS` naming them. Client info is optional.
2. When headers are supplied: `Mcp-Protocol-Version` must equal the envelope's version, `Mcp-Method` must equal the body method, and `Mcp-Name` must equal the named parameter for `tools/call`, `prompts/get`, `resources/read`. A mismatch is `HEADER_MISMATCH`.
3. The protocol version must be a string this server serves. A non-string is `INVALID_PARAMS` (a shape defect, not a negotiation answer); an unsupported string is `UNSUPPORTED_PROTOCOL_VERSION` with `{supported, requested}` data.

Method existence is deliberately *not* a rung: dispatch is the single source of truth, so custom methods route.

The same file owns the `Mcp-Param-*` header codec. A tool's input schema may annotate a property with `x-mcp-header: "token"`, and then `tools/call` mirrors that argument into an HTTP header. `find_invalid_x_mcp_header` walks the schema and enforces: reachable through a pure `properties` chain, an RFC 9110 token, unique case-insensitively, and only on string/integer/boolean properties. `encode_header_value` base64-wraps values that would not survive an HTTP round trip, using an `=?base64?...?=` sentinel, and `decode_header_value` rejects non-canonical base64 so a corrupt header cannot accidentally equal a body value. `validate_mcp_param_headers` compares headers to arguments on the server side; integer properties compare numerically for canonical decimals.

`ERROR_CODE_HTTP_STATUS` maps JSON-RPC codes to HTTP status: parse/invalid/mismatch/unsupported → 400, method not found → 404, and unmapped codes (including `INTERNAL_ERROR`) → the caller's default, typically 200.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `SessionMessage` | `message.py` | `message: JSONRPCMessage`, `metadata: MessageMetadata` | Wire message plus transport facts. |
| `ClientMessageMetadata` | `message.py` | `resumption_token`, `on_resumption_token_update`, `headers` | Client-side transport hints. |
| `ServerMessageMetadata` | `message.py` | `related_request_id`, `request_context`, `close_sse_stream`, `close_standalone_sse_stream`, `on_request_unanswered`, `can_send_request` | Server-side transport facts. |
| `TransportContext` | `transport_context.py` | `kind`, `can_send_request`, `headers` | Immutable per-message transport summary seen by handlers. |
| `CallOptions` | `dispatcher.py` | `request_id`, `timeout`, `cancel_on_abandon`, `on_progress`, `resumption_token`, `on_resumption_token`, `headers`, `_span` | Per-call knobs. |
| `_Pending` | `jsonrpc_dispatcher.py` | `send`, `receive`, `on_progress` | One outbound request awaiting its answer. |
| `_InFlight` | `jsonrpc_dispatcher.py` | `scope: CancelScope`, `dctx` | One inbound request being handled. |
| `_JSONRPCDispatchContext` | `jsonrpc_dispatcher.py` | `transport`, `_request_id`, `progress_token`, `cancel_requested`, `_closed` | Concrete back-channel. |
| `_Failure` | `jsonrpc_dispatcher.py` | `error: ErrorData`, `error_type`, `cause` | Error outcome delivered to a waiter. |
| `MCPMessage` | `_middleware.py` | `method`, `params`, `is_notification`, `context` | A message passing through middleware. |
| `RequestClock` | `_request_clock.py` | `_budget`, `_scope`, `_pauses`, `abandoned` | Pausable timeout. |

## Pseudocode

The outbound request, simplified from `JSONRPCDispatcher.send_raw_request`:

```python
async def send_raw_request(method, params, opts):
    if closed: raise ConnectionClosedError()
    if not running: raise RuntimeError("called before run()")
    request_id, pending_key = choose_id(opts.get("request_id"))
    if pending_key in pending: raise ValueError("id already in flight")
    if opts.get("on_progress"):
        params.setdefault("_meta", {})["progressToken"] = request_id
    send, receive = memory_stream(buffer=1)
    pending[pending_key] = Pending(send, receive, opts.get("on_progress"))
    metadata = plan_outbound(related_request_id, opts).metadata
    try:
        with send_span(method, params) as span:
            write(JSONRPCRequest(id=request_id, method=method, params=params), metadata)
            with request_clock(opts.get("timeout")) as clock:
                clock.start()            # the clock starts after the write
                outcome = await receive.receive()
    except TimeoutError:
        if cancel_on_abandon:
            shielded_cancel_notification(request_id, "timed out")
        raise RequestTimeoutError()
    except Cancelled:
        if cancel_on_abandon and write_started:
            shielded_cancel_notification(request_id, "caller cancelled")
        raise
    finally:
        pending.pop(pending_key)
        send.close(); receive.close()
    if isinstance(outcome, Failure): raise outcome.error_type.from_error_data(outcome.error)
    return outcome
```

The inbound request, simplified from `_handle_request`:

```python
async def handle_request(req, dctx, scope, on_request):
    answered = False
    failure = None
    try:
        with scope:                        # peer cancel cancels this scope
            try:
                result = await on_request(dctx, req.method, req.params)
            finally:
                dctx.close()
                in_flight.pop(req.id, None) if in_flight[req.id].dctx is dctx
            if not dctx.cancel_requested.is_set():
                answered = True
                await write_result(req.id, result)
    except Cancelled:
        if not answered and not dctx.cancel_requested.is_set():
            shielded_write_error(req.id, CONNECTION_CLOSED, timeout=1)
        raise
    except Exception as e:
        error = mcp_error(e) or validation_error(e) or internal_error(e)
        if not dctx.cancel_requested.is_set():
            answered = True
            await write_error(req.id, error)
        failure = e if raise_handler_exceptions else None
    if not answered:
        await settle_unanswered(dctx)      # transport hook, no wire answer
    if failure: raise failure
```

The receive loop:

```python
async def run(on_request, on_notify, on_notify_intercept):
    with write_stream, task_group() as tg:
        running = True
        task_status.started()
        async for item in read_stream:
            if isinstance(item, Exception):
                await observe_stream_exception(item); continue
            match item.message:
                case Request():
                    spawn(handle_request, item, on_request)   # inline methods park the loop
                case Notification():
                    intercept_cancel_and_progress(item)
                    if not on_notify_intercept(item): spawn(on_notify, item)
                case Response() | Error():
                    resolve_pending(item)
        fan_out_connection_closed()      # wake every waiter
        tg.cancel_scope.cancel()          # cancel in-flight handlers
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `peer_cancel_mode` | `JSONRPCDispatcher(...)` | `"interrupt"` cancels the handler scope; `"signal"` only sets `ctx.cancel_requested`. |
| `raise_handler_exceptions` | `JSONRPCDispatcher(...)`, `DirectDispatcher(...)` | Re-raise handler exceptions after answering; also controls whether the wire error carries the exception text. |
| `inline_methods` | `JSONRPCDispatcher(...)` | Methods awaited in read order before the next message is dequeued. |
| `on_stream_exception` | `JSONRPCDispatcher(...)` | Observer for `Exception` items on the read stream; awaited inline. |
| `transport_builder` | `JSONRPCDispatcher(...)` | Builds each message's `TransportContext` from its metadata. |
| `notify_filter` | attribute on both dispatchers | Change or drop inbound notifications before anything acts on them. |
| `CallOptions["timeout"]` | per call | Pausable request timeout. |
| `CallOptions["cancel_on_abandon"]` | per call | Send `notifications/cancelled` on timeout or cancellation (default True). |
| `CallOptions["on_progress"]` | per call | Receive progress for this request. |
| `supported_modern_versions` | `classify_inbound_request(...)` | Protocol revisions accepted on the per-request-envelope path. |
| `MCP_PROTOCOL_VERSION_HEADER`, `MCP_METHOD_HEADER`, `MCP_NAME_HEADER` | `inbound.py` | Header names used by the ladder and by clients when emitting. |

## How it connects

- **Above:** `ClientSession` builds a `JSONRPCDispatcher`, hands it `on_request` / `on_notify` callbacks, and uses `send_raw_request` for every typed client call. The server's `Connection` does the same on the server side. `ClientPeer` and `BaseContext` sit on the `Outbound` interface this layer defines.
- **Below:** transports deliver `SessionMessage` items on a read stream and consume them from a write stream. `stdio`, SSE and Streamable HTTP all satisfy the same stream contract, which is why the dispatcher never imports a transport.
- **Sideways:** `shared/_middleware.py` wraps sends with user middleware; `_otel.py` adds spans and trace propagation; `_request_clock.py` supplies the pausable timeout; `inbound.py` is used by the HTTP transports to validate modern requests before dispatch.

## Not confirmed

- The `Dispatcher` docstring names gRPC as a possible wire encoding below this layer. At this commit the repo has a gRPC server entrypoint, but I did not find a gRPC `Dispatcher` implementation, so the claim that gRPC plugs in here is (not confirmed).
- Duplicate inbound request ids are documented in code as blind-overwriting. I did not find a test that pins whether a future release will reject them instead.
