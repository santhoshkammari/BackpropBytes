# 06. Client transports: stdio, SSE and Streamable HTTP

> Scope: `src/mcp/client/_transport.py`, `stdio.py`, `sse.py`, `streamable_http.py`, `session_group.py`, `src/mcp/os/posix/utilities.py`, `src/mcp/os/win32/utilities.py`, `src/mcp/shared/_httpx_utils.py`, `src/mcp/shared/_context_streams.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph APP["Application"]
        CLIENT["Client(server=...)"]
        GROUP["ClientSessionGroup"]
    end
    subgraph TRANSPORTS["Transport context managers"]
        STDIO["stdio_client"]
        SSE["sse_client (legacy)"]
        HTTP["streamable_http_client"]
        MEM["InMemoryTransport"]
    end
    subgraph STREAMS["What every transport yields"]
        READ["read_stream: SessionMessage or Exception"]
        WRITE["write_stream: SessionMessage"]
    end
    subgraph LOWER["Shared plumbing"]
        HX["_httpx_utils: redirect policy, client factory"]
        CS["_context_streams: context-preserving streams"]
        OS["os.posix / os.win32: process-tree control"]
    end
    CLIENT --> STDIO
    CLIENT --> HTTP
    CLIENT --> MEM
    GROUP --> STDIO
    GROUP --> SSE
    GROUP --> HTTP
    STDIO --> READ
    SSE --> READ
    HTTP --> READ
    MEM --> READ
    STDIO --> WRITE
    SSE --> WRITE
    HTTP --> WRITE
    MEM --> WRITE
    STDIO --> OS
    SSE --> HX
    HTTP --> HX
    STDIO --> CS
    SSE --> CS
    HTTP --> CS
    READ --> SESSION["ClientSession / dispatcher"]
    WRITE --> SESSION
```

Every transport has the same shape: an async context manager that yields a pair of in-memory streams. Above it sits the session; below it sits a wire (a subprocess pipe, an SSE connection, or HTTP requests). Swapping transports changes bytes on the wire, never the session API.

## What this part does

**What goes in:** either a URL (`https://host/mcp`), a `StdioServerParameters` (a command to spawn), or a pre-built `Transport`.

**What comes out:** `TransportStreams`, a pair `(read_stream, write_stream)` of anyio memory streams that the dispatcher reads and writes.

- `read_stream` carries `SessionMessage | Exception`: parsed messages, or a parse error handed forward as a value so the waiting request can fail instead of hanging.
- `write_stream` carries `SessionMessage`: the dispatcher writes a message, the transport encodes and sends it.

**Why three transports:** the protocol grew. SSE was the first HTTP transport: a long-lived GET stream for server-to-client messages plus a separate POST endpoint for client messages. Streamable HTTP replaced it with one endpoint where each message is a POST and the response may itself be an SSE stream. stdio is the local case, and it needs the most process hygiene, because a transport bug there leaks a server process rather than a socket.

## File map

| Path | One line |
|---|---|
| `client/_transport.py` | The `Transport` protocol and the `TransportStreams` alias. |
| `client/stdio.py` | Spawns the server subprocess, two pipe tasks, a bounded shutdown ladder. |
| `client/sse.py` | Legacy SSE transport: GET event stream, `endpoint` event, POST per message. |
| `client/streamable_http.py` | `StreamableHTTPTransport` plus `streamable_http_client`: POST-per-message, optional GET stream, resumption, cancellation translation. |
| `client/session_group.py` | `ClientSessionGroup`: many servers behind one aggregated tool/prompt/resource namespace. |
| `os/posix/utilities.py` | `terminate_posix_process_tree`: SIGTERM the group, poll, SIGKILL. |
| `os/win32/utilities.py` | Windows spawn (`FallbackProcess`, Job Objects), executable resolution, job termination. |
| `shared/_httpx_utils.py` | `create_mcp_http_client`, same-origin redirect helpers, `RedirectAwareAuth`. |
| `shared/_context_streams.py` | Memory streams that carry each sender's `contextvars` context to the receiver. |

## How it works, step by step

### The transport contract

`_transport.py` is tiny: a `Transport` is an `AbstractAsyncContextManager` yielding `TransportStreams`, where `TransportStreams = tuple[ContextReceiveStream[SessionMessage | Exception], ContextSendStream[SessionMessage]]`.

The streams are not plain `anyio.create_memory_object_stream` results. `_context_streams.py` wraps them so that `send()` captures the sender's context (`contextvars.copy_context()`) and the receiver can run work in it: `receive()` returns the item, and `last_context` holds the sender's context. The transports use it in their write loops, `sender_ctx.run(tg.start_soon, handler, message)`, so a message is handled under the context that produced it, even in a shared task group.

### stdio: a subprocess with a shutdown ladder

`StdioServerParameters` is a pydantic model with `command`, `args`, `env`, `cwd`, `encoding` (utf-8), and `encoding_error_handler` (`replace` by default). `env` is merged over a whitelist: on POSIX `HOME, LOGNAME, PATH, SHELL, TERM, USER`; on Windows `APPDATA, COMSPEC, HOMEDRIVE, HOMEPATH, LOCALAPPDATA, PATH, PATHEXT, ...`. Values starting with `()` are dropped because they would be exported shell functions, a code-execution risk.

The process is spawned in its own kill scope: `start_new_session=True` on POSIX (a new process group), a Job Object on Windows. Then `stdio_client` creates two rendezvous memory stream pairs (capacity 0) and starts two tasks:

- `stdout_reader` reads text from the child's stdout, line by line. It buffers chunks until a newline, splits, and parses each line with `jsonrpc_message_adapter.validate_json`. A parse failure is sent as an `Exception` value; a response whose only problem is undecodable text is turned into a `PARSE_ERROR` reply carrying the original id (`_undecodable_response_error` strips JSON escapes and replaces bad bytes, then re-parses just for the id). On exit it drains remaining stdout, shielded, so a server flushing buffered output cannot block on a full pipe.
- `stdin_writer` serializes each outbound message with `model_dump_json(by_alias=True, exclude_unset=True)`, appends a newline, and writes it to the child's stdin. Outbound encoding is strict unless the caller explicitly set `encoding_error_handler`: the lenient default exists for the server's output, not to rewrite what the caller sends.

The interesting part is teardown. On exit from the `async with`, `shutdown()` runs inside a shielded cancel scope, with every wait bounded:

```mermaid
sequenceDiagram
    participant S as stdio_client
    participant R as stdout_reader
    participant W as stdin_writer
    participant P as server process
    S->>R: close read_stream (reader goes to drain)
    S->>W: close write_stream
    S->>W: wait up to 0.5 s for flush
    S->>P: close stdin (EOF)
    S->>P: wait up to 2 s for exit
    alt still alive
        S->>P: SIGTERM process group
        S->>P: poll 10 ms up to 2 s
        S->>P: SIGKILL group
        S->>P: wait up to 2 s to reap
    end
    S->>S: close job (Windows), stdout pipe, subprocess transport
```

The order matters. Closing the read stream first unblocks the reader into its drain: a server stuck writing stdout cannot read its stdin, so draining is what lets the flush complete. Closing stdin is the spec's first shutdown signal; the grace period, the tree-wide kill and the bounded waits are SDK policy. `_wait_for_process_exit` polls `returncode` instead of awaiting `process.wait()`, because on asyncio 3.11+ `wait()` also waits for pipe EOF, and an inherited pipe in a child would make an exited server look hung.

POSIX termination (`terminate_posix_process_tree`) sends `SIGTERM` to the process group, using the leader's pid as pgid (never `getpgid()`, which fails once the leader is reaped even with live members). It polls `killpg(pgid, 0)` every 10 ms; only `ESRCH` proves the group is gone, while `EPERM` is ambiguous (zombies, foreign-euid members) so it keeps waiting. After the timeout it sends `SIGKILL`. Daemonizers that leave the group escape by design.

On Windows, `_create_platform_compatible_process` either uses the asyncio subprocess support or a `FallbackProcess` wrapping `subprocess.Popen` with anyio file streams (for event loops without async subprocesses), and puts the child in a Job Object configured to kill on close. Executable resolution tries the bare name, then `.cmd`, `.bat`, `.exe`, `.ps1`.

### SSE: the legacy two-endpoint transport

`sse_client(url, headers, timeout=5, sse_read_timeout=300, httpx_client_factory, auth, on_session_created, max_sse_event_size)` opens a GET event stream and two memory stream pairs. The reader handles two event types:

- `endpoint`: the data is the URL for POSTing client messages. It is joined against the connection URL and its origin must match the connection origin (`scheme` and `netloc`), else `ValueError`. Its query may carry `sessionId` or `session_id`, which is reported through `on_session_created`. `task_status.started(endpoint_url)` releases the main block.
- `message`: JSON-RPC text. Empty data (keep-alive) is skipped. Parse errors are sent to the read stream as exceptions; messages are sent as `SessionMessage`.

The writer POSTs each message as JSON to the endpoint URL. It tags the httpx request with extensions: the original server URL, the message kind (request, response, notification), and an SSE marker. These extensions let the auth layer and redirect logic know what the request really is even after a redirect. If a POST fails, the request that hit it is answered with a synthesized `CONNECTION_CLOSED` error; if the failed message was a response, the reader scope is cancelled too, since the server would otherwise wait forever. Per-message POSTs run under the sender's context (`sender_ctx.run(tg.start_soon, ...)`).

SSE has no session termination and no server-initiated reconnection logic beyond the reader ending. It is kept for old servers.

### Streamable HTTP: one endpoint, POST per message

`streamable_http_client(url, http_client=None, terminate_on_close=True, max_sse_event_size=1 MiB, keep_open_on_network_error=False)` builds a `StreamableHTTPTransport` and one task group with:

- `post_writer`: consumes the write stream.
- `handle_get_stream`: starts only after the client sends `notifications/initialized`, and only if there is a session id.
- `terminate_session`: a DELETE on exit when a session id exists and `terminate_on_close` is set.

```mermaid
sequenceDiagram
    participant C as Client
    participant T as StreamableHTTPTransport
    participant S as Server
    C->>T: initialize POST
    S-->>T: response with mcp-session-id
    T->>T: store session id
    C->>T: notifications/initialized
    T->>S: start GET stream
    C->>T: tools/call POST
    S-->>T: 200, SSE body with response
    T-->>C: response pushed to read_stream
    C->>T: context exit
    T->>S: DELETE (session termination)
```

`post_writer` treats requests and non-requests differently. A request's POST runs in its own task inside a registered `CancelScope`, recorded in `_in_flight_posts` before the task starts, so an abandon signal that arrives first can still find it. A notification or response is posted inline. For each request the transport also caches the stamped `Mcp-Protocol-Version` header, because transport-internal GET/DELETE and dispatcher-written replies bypass the session's stamp but still need the negotiated version. The cache is cleared when `initialize` is dequeued, so a probe-stamped value cannot leak onto the handshake.

`_handle_post_request` reads the response:

| Response | Meaning | What the transport does |
|---|---|---|
| 202 | Accepted | For a request: answer it with `INVALID_REQUEST`, since no response will follow. |
| 200 `application/json` | Single JSON-RPC reply | Parse, force the id to the request's id if the server sent `null`, push to read stream. |
| 200 `text/event-stream` | Streamed reply | Consume events; responses end the stream; reconnect with `Last-Event-ID` if the stream drops after an id was seen. |
| 400, 404, ... | HTTP error | If the body is a JSON-RPC error, surface it; else synthesize `SessionNotFoundError` (404 with a session header, legacy), `METHOD_NOT_FOUND` (404 with no session), `INVALID_REQUEST` ("Session terminated"), or `INTERNAL_ERROR`. |
| Redirect not followed | Off-origin redirect | Fail the request with `INVALID_REQUEST` naming the location. |

The GET stream carries server-initiated messages. Every SSE event id is remembered as `last_event_id` and every `retry` field as a reconnect delay. On a drop it reconnects with `Last-Event-ID`, up to `MAX_RECONNECTION_ATTEMPTS = 2`; a `405` means the server offers no GET stream and the loop returns. If reconnection fails because authorization is broken, it waits for `_post_succeeded` (set by any successful POST that carried an `Authorization` header) and restarts once, which covers a token refresh that only the POST path completed.

Resumption is the same mechanism for a request: if `ClientMessageMetadata.resumption_token` is set, the message is sent as a GET with `Last-Event-ID` instead of a POST. Events on that stream may be priming events (empty data, with an id); their id updates the resumption token through `on_resumption_token_update`. Response ids are rewritten to the original request id, because the resumed stream may replay them in a different form.

Cancellation is where the two protocol eras diverge. The 2026 wire has no client-to-server notifications over streamable HTTP: closing a request's response stream is the cancel signal. The dispatcher still emits the courtesy `notifications/cancelled` frame as its abandon signal, so `_consume_modern_cancellation` translates it: if the named request has a POST in flight, that POST's recorded era decides (abort and swallow at 2026, post the frame below it otherwise); with no POST to consult, the cached negotiated version decides. The `_InFlightPost` record stores the era at dequeue time, so a later cancel is interpreted under the era the request actually ran with.

Session termination sends DELETE with the protocol version header, ignores `405`, and warns on other non-2xx. When the surrounding scope is already cancelled it still sends the request, but shielded and abandoned after 5 seconds, and it sets a "no interactive login" extension so an expired token cannot pop an OAuth flow during teardown.

Every message's POST can also be abandoned: if the SSE response stream ends without a response and there is no event id to resume from, `_resolve_abandoned_request` synthesizes a `ConnectionClosedError` for the waiter. Without it a listen stream (no read timeout) would hang forever.

### Same-origin redirect policy

httpx2 is created with `follow_redirects` off. The transports implement their own policy in `_httpx_utils.py`:

- `_within_origin(url, location)` accepts the same scheme, host and port, or the http→https upgrade on default ports.
- `next_request_within_origin(response)` accepts a redirect only if httpx2 built a next request, the method is unchanged (307/308, or any redirect of a GET; a 301/302/303 POST would become a body-less GET and lose the message), the URL stays on the origin, and no new userinfo appears (httpx2 would send it as Basic auth).
- `stream_within_origin`, `request_within_origin` and `sse_within_origin` drive the loop, following at most `client.max_redirects` accepted redirects and yielding the unfollowed redirect response otherwise.

The rationale: an MCP transport talks to one configured endpoint, and headers, auth and body were configured for that endpoint. Following a redirect elsewhere would leak them. The `RedirectAwareAuth` base class applies the same rule to the requests an OAuth flow makes during authentication (metadata discovery, registration, token), since httpx2 applies the per-request redirect setting to the auth flow too. It also re-adds the `User-Agent` of the request being authenticated, which httpx2 does not copy to auth-flow requests.

### ClientSessionGroup: many servers, one namespace

`ClientSessionGroup` is a convenience layer over several single-server sessions. `connect_to_server(server_params, session_params)` accepts `StdioServerParameters`, `SseServerParameters` or `StreamableHttpParameters`, enters the matching transport, builds a `ClientSession`, initializes it, then aggregates `prompts/list`, `resources/list` and `tools/list` into group dictionaries.

- A `component_name_hook(name, server_info)` may rename each component to avoid collisions; without it, a duplicate name raises `MCPError(INVALID_PARAMS)`.
- A reverse index (`_ComponentNames` per session) makes `disconnect_from_server(session)` remove exactly that session's components.
- `call_tool(name, ...)` looks up the owning session by aggregated tool name and forwards with the session's tool name.
- Each connection has its own `AsyncExitStack`, registered in the group's main stack, so one server can be disconnected without unwinding the others.

## Key data structures

| Type | Module | Fields | Role |
|---|---|---|---|
| `Transport` | `_transport.py` | `__aenter__` → `TransportStreams` | The common shape of every client transport. |
| `StdioServerParameters` | `stdio.py` | `command`, `args`, `env`, `cwd`, `encoding`, `encoding_error_handler` | How to spawn a stdio server. |
| `SseServerParameters` | `session_group.py` | `url`, `headers`, `timeout`, `sse_read_timeout` | How to reach an SSE server. |
| `StreamableHttpParameters` | `session_group.py` | `url`, `headers`, `timeout`, `sse_read_timeout`, `terminate_on_close`, `max_sse_event_size`, `keep_open_on_network_error` | How to reach a Streamable HTTP server. |
| `StreamableHTTPTransport` | `streamable_http.py` | `url`, `session_id`, `_protocol_version_header`, `_in_flight_posts`, `_post_succeeded` | State of one HTTP transport instance. |
| `RequestContext` | `streamable_http.py` | `client`, `session_id`, `session_message`, `metadata`, `read_stream_writer` | One message being sent. |
| `_InFlightPost` | `streamable_http.py` | `scope`, `modern` | Abort scope and era of a request POST. |
| `ClientSessionParameters` | `session_group.py` | `read_timeout_seconds`, callbacks, `client_info` | Session options for each group member. |
| `ContextReceiveStream` / `ContextSendStream` | `_context_streams.py` | item, `last_context` | Streams that carry the sender's context. |

## Pseudocode

`stdio_client`, simplified:

```python
async def stdio_client(server, errlog=sys.stderr):
    process = await spawn(server.command, server.args, env=merged_env(server.env),
                          cwd=server.cwd, start_new_session=True)
    read_w, read = memory_stream(capacity=0)
    write, write_r = memory_stream(capacity=0)
    async def reader():
        for line in lines(process.stdout):          # buffered until newline
            await read_w.send(parse(line))          # SessionMessage or Exception
        await drain(process.stdout)                 # shielded
    async def writer():
        for message in write_r:
            await process.stdin.send(encode(message) + b"\n")
    async with task_group() as tg:
        tg.start_soon(reader); tg.start_soon(writer)
        yield read, write
        with CancelScope(shield=True):              # bounded waits inside
            read.close(); write.close()             # unblock reader and flush
            await wait_or_timeout(0.5, writer_done)
            await stop_server(process)              # stdin close, 2 s, SIGTERM, 2 s, SIGKILL
```

`StreamableHTTPTransport._handle_post_request`, simplified:

```python
async def _handle_post_request(self, ctx):
    headers = self._prepare_headers() | (ctx.metadata.headers or {})
    async with stream_within_origin(ctx.client, "POST", self.url, json=dump(message),
                                    headers=headers, extensions={...}) as response:
        if response.status == 202:
            if is_request(message): resolve_with_error(message.id, INVALID_REQUEST)
            return
        if response.status >= 400:
            body_error = try_parse_jsonrpc_error(response)
            if is_request(message):
                send(body_error or synthesized_error(response.status))
            return
        if is_initialize(message): self.session_id = response.headers.get("mcp-session-id")
        if is_request(message):
            if content_type == "application/json": await self._handle_json_response(...)
            elif content_type == "text/event-stream": await self._handle_sse_response(...)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `command`, `args`, `env`, `cwd` | `StdioServerParameters` | The subprocess to spawn. |
| `encoding`, `encoding_error_handler` | `StdioServerParameters` | Text codec; inbound `strict` becomes `surrogateescape` so only the bad line fails; outbound stays strict unless set. |
| `errlog` | `stdio_client(...)` | Where the child's stderr goes (default `sys.stderr`). |
| `timeout` | `sse_client(...)` | HTTP timeout for non-stream operations (default 5 s). |
| `sse_read_timeout` | `sse_client(...)` | How long to wait for the next SSE event (default 300 s). |
| `max_sse_event_size` | `sse_client`, `streamable_http_client` | Bytes buffered for one SSE event; `None` disables the limit. |
| `terminate_on_close` | `streamable_http_client` | Send DELETE to end the session on exit (default True). |
| `keep_open_on_network_error` | `streamable_http_client` | Keep the transport open after a network error; the failed call raises `ConnectionClosedError`. |
| `http_client` | `streamable_http_client` | Pre-configured client (headers, auth, timeouts). |
| `auth` | `sse_client` | `httpx2.Auth` (see §07). |
| `on_session_created` | `sse_client` | Callback with the session id parsed from the endpoint URL. |
| `component_name_hook` | `ClientSessionGroup` | Rename aggregated components to avoid collisions. |

## How it connects

- **To §03:** each transport yields streams that feed `JSONRPCDispatcher`; message correlation, timeouts and cancellation live there.
- **To §05:** `Client.__post_init__` picks one of these transports from its `server` field, and `Client` adds `auth`/`keep_open_on_network_error` only where the transport allows them.
- **To §07:** `sse_client(auth=...)` and `streamable_http_client(http_client=...)` are the two places OAuth plugs in; `RedirectAwareAuth` lives in the shared HTTP utilities.
- **To §10:** the server transports mirror these: `stdio_server`, SSE and Streamable HTTP on the server side.
- **To §04:** `_context_streams`, `_httpx_utils` and `SessionMessage` are shared-layer pieces used here.

## Not confirmed

- I read the Windows path (`os/win32/utilities.py`) at its public surface only (spawn, executable resolution, Job Object lifecycle); it cannot run on this Linux box, so its behavior is from reading, not execution.
- The SSE transport is marked legacy by its role, but the code still supports `on_session_created` and origin checks; I did not run it against a live server.
- The interaction between `_post_succeeded` and the GET-stream authorization retry is described from the code; I did not reproduce the failed-auth scenario.
