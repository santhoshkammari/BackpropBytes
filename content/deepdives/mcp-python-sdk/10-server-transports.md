# 10. Server transports: stdio, SSE and Streamable HTTP

> Scope: `src/mcp/server/stdio.py`, `sse.py`, `streamable_http.py`, `streamable_http_manager.py`, `_streamable_http_modern.py`, `transport_security.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph ENTRY["What a client opens"]
        PIPE["stdin/stdout pipe"]
        GET["GET /sse (legacy)"]
        POST["POST /messages (legacy)"]
        HTTP["POST / GET / DELETE (streamable)"]
    end
    subgraph SERVER["Server side"]
        STDIO["stdio_server"]
        SSE["SseServerTransport"]
        MGR["StreamableHTTPSessionManager"]
        OLD["StreamableHTTPServerTransport (handshake era)"]
        NEW["handle_modern_request (2026-07-28)"]
        SEC["TransportSecurityMiddleware + RequestBodyLimitMiddleware"]
    end
    subgraph CORE["Below the transport"]
        RS["read_stream: SessionMessage | Exception"]
        WS["write_stream: SessionMessage"]
        LOOP["serve_loop / serve_connection / serve_one"]
    end
    PIPE --> STDIO
    GET --> SSE
    POST --> SSE
    HTTP --> SEC
    SEC --> MGR
    MGR -->|"version header in handshake set or absent"| OLD
    MGR -->|"version header modern"| NEW
    STDIO --> RS
    STDIO --> WS
    SSE --> RS
    SSE --> WS
    OLD --> LOOP
    NEW --> LOOP
    RS --> LOOP
    WS --> LOOP
```

Every transport's job is the same: turn bytes on some channel into `SessionMessage` objects on a read stream, and write messages from a write stream back out. What differs is framing (one JSON line per message on stdio, SSE events over HTTP), addressing (a session id, a request id, or nothing), and who owns the connection's lifetime.

## What this part does

**What goes in:** raw bytes from a pipe or an HTTP request. On stdio, a newline-delimited JSON-RPC message. On SSE, a POST body tied to a `session_id` query parameter. On Streamable HTTP, a POST with one JSON-RPC message, a GET that wants a notification stream, or a DELETE that ends the session.

**What comes out:** a pair of streams per connection (`read_stream` carrying `SessionMessage | Exception`, `write_stream` carrying `SessionMessage`), plus the HTTP responses a client sees: `202 Accepted` for a message, an SSE stream for a request, `404` for an unknown session, `413` for an oversized body, and so on.

**The design idea:** the transport never knows what a method means. It parses the envelope, validates the session and the headers, routes the message to the right per-request stream, and hands it to the dispatcher loop. At this commit the HTTP side is split in two: a handshake-era transport with sessions and back-channels (`streamable_http.py`), and a modern single-exchange path (`_streamable_http_modern.py`) where one POST is the whole conversation. The session manager is the switch between them, chosen from the `MCP-Protocol-Version` header.

## File map

| Path | One line |
|---|---|
| `server/stdio.py` | `stdio_server`: claims fd 0/1, serves newline JSON over them. |
| `server/sse.py` | `SseServerTransport`: the legacy two-endpoint HTTP transport (GET stream + POST messages). |
| `server/streamable_http.py` | `StreamableHTTPServerTransport`, `EventStore`, `EventMessage`: sessions, per-request SSE streams, resumability. |
| `server/streamable_http_manager.py` | `StreamableHTTPSessionManager`: session table, admission, era routing, `run()` lifespan. |
| `server/_streamable_http_modern.py` | Single-exchange HTTP for 2026-07-28: classify, validate headers, dispatch, write. |
| `server/transport_security.py` | Host/Origin validation (DNS-rebinding protection) and the request-body size limit. |

## How it works, step by step

### stdio: claiming the process's own file descriptors

`stdio_server()` is the only transport with no network and no session. Its problem is that a server process wants `stdout` for the wire, but handlers, libraries and child processes also write to `stdout` and would corrupt frames. So while serving:

- fd 0 (stdin) is pointed at `/dev/null`: handlers and children read EOF.
- fd 1 (stdout) is pointed at a duplicate of stderr: stray prints go to logs, not the wire.

The wire itself keeps working because the transport first duplicates fd 0/1 onto a private descriptor above 2 (`F_DUPFD_CLOEXEC` with a minimum of 3 on POSIX, `os.dup` plus a range check on Windows), then `dup2`s the diversion onto the standard fd. It serves the private duplicate as `os.fdopen(private_fd, mode, closefd=False)`: a worker thread may still be blocked on that descriptor after the transport exits, so it must never be closed and recycled underneath it.

The claim is process-global and guarded by a lock plus a `_claims` dict. A second concurrent `stdio_server()` raises `RuntimeError` instead of fighting over the same descriptors. Release restores the wire with `dup2(private_fd, fd)` and only then deregisters; if the restore fails, the claim is kept so a successor is refused rather than fed a diverted descriptor. Every failure path is arranged to land on the safe side. Explicit `stdin=`/`stdout=` streams skip the claim entirely.

Then two tasks run in a task group:

- `stdin_reader` validates each line with `jsonrpc_message_adapter.validate_json` and `check_request_id` (the id must be a string, integer or null, not a bool or float). A malformed line that still carries a request id gets an error reply written straight to the write stream (`error_reply`), and the exception is also forwarded on the read stream so the dispatcher can log it.
- `stdout_writer` serialises each message with `model_dump_json(by_alias=True, exclude_unset=True)` and flushes after every line.

Both catch `ClosedResourceError` and return, so closing one side ends cleanly. The `finally` restores stdout then stdin (reverse order of acquisition).

### SSE: the legacy two-endpoint transport

`SseServerTransport("/messages/")` implements the pre-Streamable-HTTP design: a long-lived GET stream for server→client messages and a POST endpoint for client→server messages.

- On GET, `connect_sse` validates headers, creates a session UUID, registers `read_stream_writer` in `_read_stream_writers[session_id]`, and starts an `EventSourceResponse`. The first SSE event is `endpoint` with the data `"/messages/?session_id=<hex>"`, so the client learns where to POST. Then each `SessionMessage` written by the server becomes an SSE `message` event.
- On POST, `handle_post_message` accepts only POST, enforces the body limit, validates the session id (`UUID(hex=...)`), looks up the writer, parses one JSON-RPC message, answers `202 Accepted`, and only then pushes the message to the writer. The parse error path answers `400` and forwards the exception to the dispatcher.

The endpoint is required to be a relative path: `"://"`, a leading `//`, `?` or `#` is rejected, because the client must post back to the same origin it opened the SSE connection to.

A session is bound to the credential that created it. `_session_owners[session_id]` records the `AuthorizationContext` of an authenticated GET, and a POST for that session from a different credential gets exactly the same `404` as an unknown session, so the endpoint does not reveal that the session exists.

### Streamable HTTP, handshake era: sessions and per-request streams

`StreamableHTTPServerTransport` is the workhorse. One instance per session, with `connect()` yielding the streams the dispatcher loop consumes and a `message_router` task that demultiplexes everything the server writes.

The state:

- `_read_stream_writer` / `_read_stream`: inbound messages for the dispatcher.
- `_write_stream` / `_write_stream_reader`: outbound messages from the server.
- `_request_streams: dict[RequestId | "_GET_stream", (send, receive)]`: one pair per in-flight request, plus one for the standalone GET stream.
- `_sse_stream_writers: dict[RequestId, send]`: the SSE writer per request, so `close_sse_stream()` can close just that HTTP response.

The routing rule is the heart of `message_router`:

```python
if isinstance(message, JSONRPCResponse | JSONRPCError) and message.id is not None:
    target = str(message.id)                       # a reply goes to its request's stream
elif metadata.related_request_id is not None:
    target = str(metadata.related_request_id)      # progress/log/notification for that request
else:
    target = GET_STREAM_KEY                        # unsolicited traffic goes to the GET stream
```

Before queueing, if an `EventStore` is configured, the message is stored (`store_event(stream_id, message)`) and its event id is attached. Storage happens even when no stream is currently attached: that is what makes a session resumable. A failing store is logged and the message is sent without an id, so it simply cannot be replayed.

HTTP verbs:

- **POST** parses exactly one JSON-RPC message. Requests open a per-request SSE stream (or a JSON response, see below), send the message to the dispatcher, and end the stream when the reply arrives. Notifications and responses get `202 Accepted` and are dispatched after the response is sent. An `initialize` POST is special: if the transport already has a session id and the request presents a different one, it is a `404`.
- **GET** opens the standalone SSE stream for unsolicited server→client messages. Only one is allowed per session (`409 Conflict` otherwise). With a `Last-Event-ID` header it replays stored events instead and then tails the live stream.
- **DELETE** terminates the session (`terminate()`), after which every request for that id gets `404`.
- Anything else: `405` with `Allow: GET, POST, DELETE`.

`terminate()` marks the transport terminated and closes every request stream and the four main streams. `is_terminated` lets the session manager forget the session.

Two response modes exist. With `is_json_response_enabled=True`, the POST is answered with one JSON body: the transport waits for the first event on the request's stream and returns it. That mode removes the request-scoped back-channel: `ServerMessageMetadata.can_send_request=False` is stamped in `_message_metadata`, so a server-initiated request tied to the call raises `NoBackChannelError`, and related notifications are dropped by the router rather than queued.

Resumability is opt-in via `EventStore`. For clients at 2025-11-25 or later, a priming event (`store_event(stream_id, None)`, empty data, optional `retry`) is minted before dispatch, so the client has a cursor to resume from even if it disconnects before the first real message.

A subtle piece of the 2025-era wire: it ends a request's stream only with a response for that id. When a request settles without one (cancelled handler), `_terminate_unanswered_request` writes a `-32800` ("Request cancelled", mirroring LSP) error through the same ordered channel. The 2026 path deliberately does not do this: the spec forbids answering a cancelled request.

`idle_timeout` is implemented with an `anyio.CancelScope` created in `connect()`. `handle_request` counts requests in flight (an open GET stream counts as one) and pushes `idle_scope.deadline` to infinity while any is in flight, resetting it to `now + timeout` when the last one finishes. The host enters the scope around the message loop, so a cancelled scope ends the session.

### The session manager: admission, ownership and era routing

`StreamableHTTPSessionManager` owns the session table and the lifespan. `run()` may be entered once per instance: it enters the low-level server's lifespan, opens a task group, and on exit cancels the group and clears the tables. `_handle_request` first reads the `MCP-Protocol-Version` header:

- a value outside the handshake set (or any unknown value) goes to `handle_modern_request`;
- no header, or a handshake version, goes to the stateful or stateless handshake-era path.

That is header-only era routing, with a TODO for body-primary classification.

Stateful mode keeps `_server_instances: dict[str, transport]` and `_session_owners: dict[str, AuthorizationContext]`:

- A known session id is served directly by its transport, after checking the credential matches; a mismatch is a `404` that looks exactly like an unknown session.
- No session id means a new session. Admission happens under `_session_creation_lock` and checks `max_sessions` (default 10 000); at the limit the answer is `503` with an `INTERNAL_ERROR` JSON-RPC body. The lock covers only admission, not serving, so a slow client cannot block others.
- An unknown or expired id is `404`.
- The opening request starts the session's server task with `serve_loop`, which reuses the manager's already-entered lifespan instead of entering it per session. If the opening request fails or is refused, the session is discarded again rather than kept.
- Idle sessions are reaped by the transport's `idle_scope` (default 30 minutes); a client DELETE discards the session immediately.

Stateless mode creates a fresh transport per request, serves only POST (`405` otherwise), and builds a born-ready `Connection.from_envelope` with `can_send_request=False`: a server-to-client request could be written to the POST's response stream, but the client's reply would have nowhere to land.

### Streamable HTTP, modern era: one POST is the exchange

At 2026-07-28 there is no `initialize`, no `Mcp-Session-Id`, no GET stream and no server-to-client requests. `handle_modern_request` is a plain ASGI handler:

1. Security check, then `405` unless POST.
2. Accept header: JSON is always required; SSE is required unless `json_response` is on.
3. Parse the body. Malformed JSON is a `PARSE_ERROR` with the id recovered from the raw text. An id-less object is treated as a notification: `202`, then dispatched only if it names a method registered with `add_method`. Anything else that is not a single request is `INVALID_REQUEST`.
4. Duplicate routing headers are rejected. Then `classify_inbound_request` checks the version, method and param headers, and a rejection is written as a JSON-RPC error with the HTTP status from `ERROR_CODE_HTTP_STATUS`.
5. `Mcp-Param-*` headers on `tools/call` are validated against the tool's input schema before any SSE machinery exists, so a violation is always a plain JSON `400`.
6. `serve_one` dispatches, with `Connection.from_envelope` and a `_SingleExchangeDispatchContext` whose back-channel is closed by construction.

The response is JSON or SSE. In JSON mode the handler runs directly and the reply is written with `200` for a result or a handler error, otherwise the mapped HTTP status. In SSE mode the handler runs as a sibling task and the response type is *deferred*:

```mermaid
sequenceDiagram
    participant H as Handler task
    participant W as ASGI writer
    H->>H: run serve_one
    alt finishes within 15s, no notification
        H-->>W: result
        W->>W: application/json + own HTTP status
    else emits a notification first, or 15s elapse
        H-->>W: first notification
        W->>W: commit text/event-stream
        W->>W: keepalive ": ping" every 15s
        H-->>W: final result as the last SSE event
    end
```

The deferral window is why kernel-dispatch errors (unknown method, missing capability, bad params) still get their spec-mandated `404`/`400`: they resolve before anything is committed. Once SSE is committed, a proxy idle-read timeout can no longer kill the stream because of the ping. If the client disconnects, `_run_until_disconnect` cancels the handler, except in JSON mode when `json_cancel_on_disconnect` is false.

### Transport security

`TransportSecurityMiddleware` is shared by all HTTP transports:

- Host is validated against `allowed_hosts` when DNS-rebinding protection is on; a missing, duplicated or mismatched Host is `421`.
- Origin is validated when present; a duplicate or disallowed Origin is `403`. An entry like `moz-extension://*` allows a whole scheme, but `http://*` and `https://*` are deliberately not wildcards: that would allow every website.
- Every POST must declare `application/json`, or it is `400`.
- `:*` at the end of an allowlist entry matches any port.

Protection is enabled by default in the settings model but the middleware's own default (no settings passed) is disabled, for backwards compatibility; the high-level server enables localhost-only protection when it binds to localhost.

`RequestBodyLimitMiddleware` sits in front of each HTTP app: it rejects a declared `Content-Length` over the limit with `413`, and also counts streamed bytes, buffering the body and replaying it to the inner app through a fake `receive`. The default is 4 MiB.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `StreamableHTTPServerTransport` | `streamable_http.py` | `mcp_session_id`, `_request_streams`, `_sse_stream_writers`, `_event_store`, `idle_scope`, `_terminated` | One HTTP session. |
| `EventMessage` | `streamable_http.py` | `message`, `event_id` | A message plus its replay id. |
| `EventStore` | `streamable_http.py` | `store_event`, `replay_events_after` | Resumability interface (user-implemented). |
| `StreamableHTTPSessionManager` | `streamable_http_manager.py` | `app`, `stateless`, `json_response`, `event_store`, `max_sessions`, `_server_instances`, `_session_owners` | Session table, admission and era routing. |
| `_SingleExchangeDispatchContext` | `_streamable_http_modern.py` | `transport`, `request_id`, `message_metadata`, `progress_token`, `sink`, `cancel_requested`, `can_send_request=False` | Dispatch context for one modern POST. |
| `TransportSecuritySettings` | `transport_security.py` | `enable_dns_rebinding_protection`, `allowed_hosts`, `allowed_origins`, `validate_host`, `validate_origin` | Host/Origin policy. |
| `SseServerTransport` | `sse.py` | `_endpoint`, `_read_stream_writers`, `_session_owners`, `_security` | Legacy SSE sessions. |
| `_StreamClaim` | `stdio.py` | `private_fd` | Ownership record for fd 0/1. |

## Pseudocode

`StreamableHTTPServerTransport._handle_post_request`, simplified:

```python
body = await request.body()
message = jsonrpc_message_adapter.validate_python(from_json(body), by_name=False)
check_request_id(message, body)
if isinstance(message, JSONRPCRequest):
    request_id = str(message.id)
    priming = await mint_priming_event(request_id, protocol_version) if resumable else None
    self._request_streams[request_id] = memory_stream(16)
    sse = EventSourceResponse(content=sse_reader, data_sender_callable=run_sse_writer)
    async with task_group() as tg:
        tg.start_soon(sse, scope, receive, send)        # headers go out now
        await self._read_stream_writer.send(session_message)
else:
    await Response(status_code=202)(scope, receive, send)
    await self._read_stream_writer.send(session_message)
```

`message_router`:

```python
async for session_message in write_stream_reader:
    message = session_message.message
    if isinstance(message, (JSONRPCResponse, JSONRPCError)) and message.id is not None:
        target = str(message.id)
    elif (related := session_message.metadata.related_request_id) is not None:
        if json_response: continue           # no wire form in JSON mode
        target = str(related)
    else:
        target = GET_STREAM_KEY
    event_id = await event_store.store_event(target, message) if event_store else None
    if target in self._request_streams:
        await self._request_streams[target][0].send(EventMessage(message, event_id))
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `json_response` | `streamable_http_app(...)`, `StreamableHTTPSessionManager` | Answer POSTs with one JSON body instead of SSE. |
| `stateless_http` | `streamable_http_app(...)` | Fresh transport per request, POST only, no sessions. |
| `event_store` | manager / transport | Enables resumability with `Last-Event-ID`. |
| `retry_interval` | manager / transport | `retry` field in SSE priming events. |
| `max_sessions` | manager | Concurrent stateful sessions (`503` beyond). Default 10 000. |
| `session_idle_timeout` | manager | Idle reap time; `None` disables. Default 1800 s. |
| `json_cancel_on_disconnect` | manager | With JSON mode, cancel a 2026 request when the client disconnects (default false). |
| `max_request_body_size` | manager, `SseServerTransport` | Body limit in bytes (default 4 MiB). |
| `security_settings` | manager, transports | `TransportSecuritySettings` for Host/Origin checks. |
| `retry_interval`, `idle_timeout` | `StreamableHTTPServerTransport` | Transport-level versions of the above. |
| `stdin`, `stdout` | `stdio_server(...)` | Explicit streams; skips the fd claim. |

## How it connects

- **To §08:** `stdio_server` is paired with `Server.run`; the session manager calls `serve_loop` per session; stateless and modern paths call `serve_connection` / `serve_one`. All of them hand the same stream pair to the kernel.
- **To §03:** the `JSONRPCDispatcher` consumes `read_stream` and writes `write_stream`; transports only frame and route.
- **To §06:** the client side of these same transports (stdio, SSE, Streamable HTTP) lives in `mcp/client/`.
- **To §09:** `MCPServer.run_stdio_async`, `sse_app` and `streamable_http_app` are the constructors that wire these transports with auth middleware and security settings.
- **To §12:** `AuthorizationContext` ownership checks on sessions and SSE writers come from the bearer-auth middleware.

## Not confirmed

- I did not run the transport test suites; behavior is read from the code and docstrings.
- The exact interplay of `EventSourceResponse` internals (sse-starlette) is described only at the level of how this code uses it.
- The replay-to-live-tail ordering window in `_replay_events` is acknowledged in the code as pre-existing and tracked separately; I did not test it.
