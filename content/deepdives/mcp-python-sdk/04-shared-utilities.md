# 04. Shared utilities

> Scope: `src/mcp/shared/context.py`, `exceptions.py`, `auth.py`, `auth_utils.py`, `_httpx_utils.py`, `_middleware.py`, `_request_clock.py`, `_otel.py`, `_stream_protocols.py`, `_context_streams.py`, `_compat.py`, `_per_request_error.py`, `_error_metadata.py`, `transport_context.py`, `uri_template.py`, `path_security.py`, `tool_name_validation.py`, `subscriptions.py`, `metadata_utils.py`, `extension.py`, `_extensions.py`, `_callable_inspection.py`, `memory.py`, `_uri_encoding.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph FOUNDATION["Foundation: context and transport vocabulary"]
        CTX["BaseContext (context.py)"]
        TC["TransportContext (transport_context.py)"]
        SM["SessionMessage + metadata (message.py)"]
        CS["Context streams (ContextSendStream / ContextReceiveStream)"]
        MEM["create_client_server_memory_streams()"]
    end
    subgraph ERRORS["Errors and timing"]
        EX["MCPError family (exceptions.py)"]
        PRE["PerRequestError"]
        RC["RequestClock + waiting_on_a_person()"]
        COMPAT["resync_tracer()"]
    end
    subgraph WIRE["Wire helpers"]
        OTEL["OTel spans and trace context"]
        HT["httpx2 client and origin-safe redirects"]
        MW["Middleware chain (send_through / run_filters)"]
    end
    subgraph MCPDATA["MCP data helpers"]
        UT["UriTemplate (RFC 6570 expand + match)"]
        PS["Path security (safe_join)"]
        TN["Tool-name validation (SEP-986)"]
        SUB["Subscription event vocabulary"]
        OA["OAuth models (RFC 6749 / 7591 / 8414 / 9728)"]
        AU["OAuth URL and PKCE helpers"]
        EXT["Extension identifier grammar"]
    end
    CTX --> TC
    CTX --> SM
    MEM --> CS
    MW --> CTX
    UT --> PS
    OA --> AU
    HT --> OA
```

`mcp/shared/` is the SDK's common floor. Both the client package and the server package import from it, and it imports from neither. That rule is what keeps the client and server from growing into each other. The folder holds four different kinds of code, and this section covers them one group at a time.

## What this part does

The folder has no single job. It has four, each shared by both ends:

1. **The vocabulary of a connection.** `BaseContext` wraps a `DispatchContext` into the context a user handler sees. `TransportContext` says what the transport knows. `SessionMessage` carries a wire message plus metadata that must not cross the wire.
2. **Cross-cutting behavior.** Errors (`MCPError` and children), the pausable request timeout, OpenTelemetry spans, middleware, and a CPython 3.11 tracing workaround.
3. **Protocol data helpers.** URI templates (expand and match), path-traversal defenses, tool-name validation, subscription events, extension identifiers, and the OAuth pydantic models plus URL/PKCE helpers.
4. **In-memory plumbing.** Context-propagating memory streams, used by tests and by `Client(server)` in-process connections.

What goes in: a `DispatchContext`, raw MCP data (URIs, tool names, tokens, paths), and HTTP requests. What comes out: a user-facing context, validated models, safe filesystem paths, matched URI variables, OTel spans, and a middleware-processed message.

## File map

| Path | One line |
|---|---|
| `context.py` | `BaseContext`: forwards transport, back-channel, progress and cancel to a wrapped `DispatchContext`; adds `meta`. |
| `transport_context.py` | `TransportContext`: frozen `kind`, `can_send_request`, `headers`. |
| `message.py` | `SessionMessage` plus `ClientMessageMetadata` / `ServerMessageMetadata`. |
| `exceptions.py` | `MCPError`, `RequestTimeoutError`, `ConnectionClosedError`, `SessionNotFoundError`, `NoBackChannelError`, `UrlElicitationRequiredError`, `MCPDeprecationWarning`. |
| `auth.py` | OAuth pydantic models: `OAuthToken`, `OAuthClientMetadata`, `OAuthClientInformationFull`, `OAuthMetadata`, `ProtectedResourceMetadata`, `AuthorizationCodeResult`. |
| `auth_utils.py` | `resource_url_from_server_url` (RFC 8707), `check_resource_allowed`, `calculate_token_expiry`. |
| `_httpx_utils.py` | `create_mcp_http_client`, origin-safe redirect helpers (`stream_within_origin`, `request_within_origin`, `sse_within_origin`), `RedirectAwareAuth`. |
| `_middleware.py` | `MCPMessage`, `SendMiddleware`, `send_through`, `run_filters`, `dump_payload`, `meta_of`, progress helpers. |
| `_request_clock.py` | `RequestClock`, `request_clock()`, `waiting_on_a_person()`, `request_was_abandoned()`. |
| `_otel.py` | `otel_span`, `SendSpan`, `send_span`, `inject_trace_context`, `extract_trace_context`, `record_result`. |
| `_stream_protocols.py` | `ReadStream` / `WriteStream` structural protocols. |
| `_context_streams.py` | `ContextSendStream`, `ContextReceiveStream`, `create_context_streams`: carry contextvars across memory streams. |
| `_compat.py` | `resync_tracer()`: re-stamps coverage tracing after a cancelled task-group join on CPython 3.11. |
| `_per_request_error.py` | `PerRequestError`, `ungroup_per_request_error`. |
| `_error_metadata.py` | `ErrorMetadata`: which exception a failed request raises. |
| `uri_template.py` | RFC 6570 parse/expand plus a non-backtracking `match()` used to route resources. |
| `_uri_encoding.py` | `RESERVED`, `encode_literal`. |
| `path_security.py` | `contains_path_traversal`, `is_absolute_path`, `safe_join`, `PathEscapeError`. |
| `tool_name_validation.py` | SEP-986 tool-name checks and warnings. |
| `subscriptions.py` | Typed event vocabulary for `subscriptions/listen`: `ToolsListChanged`, `PromptsListChanged`, `ResourcesListChanged`, `ResourceUpdated`, plus `event_to_notification`, `event_from_wire`, `event_matches`. |
| `metadata_utils.py` | `get_display_name`: title precedence for tools, resources, prompts. |
| `extension.py`, `_extensions.py` | Extension identifier grammar and the shared start/dependency check. |
| `_callable_inspection.py` | `is_async_callable`, `accepted_keywords` (what a callable really accepts, not what `inspect.signature` claims). |
| `memory.py` | `create_client_server_memory_streams()`: two context-carrying memory stream pairs. |

## How it works, step by step

### BaseContext: the handler's view

`BaseContext` is composition, not inheritance. It holds a `DispatchContext` and a `RequestParamsMeta`, and forwards: `transport`, `cancel_requested`, `can_send_request`, `send_raw_request`, `notify`, `report_progress`. It adds one thing of its own: `meta`, the inbound request's `_meta` field. Because it satisfies `Outbound`, `ClientPeer` can wrap it and give a handler typed `sample()` or `elicit_form()` calls. The server's `Context` extends it with `lifespan` and `connection`; `ClientContext` is just an alias.

### Errors: one family, one wire shape

`MCPError` carries an `ErrorData(code, message, data)`. Its constructor takes the three fields directly, and `from_error_data` / `from_jsonrpc_error` rebuild it from the wire. `__str__` returns only the message, so logs stay readable.

Four subclasses add meaning:

| Class | Code | When |
|---|---|---|
| `RequestTimeoutError` | `REQUEST_TIMEOUT` | The pausable timeout elapsed. The peer may still have acted. |
| `ConnectionClosedError` | `CONNECTION_CLOSED` | The stream closed before a response arrived. |
| `SessionNotFoundError` | server-defined | Streamable HTTP returned 404 for a request with a session id: reconnect. |
| `NoBackChannelError` | `INVALID_REQUEST` | A server-initiated request has no channel that can deliver it. |
| `UrlElicitationRequiredError` | `URL_ELICITATION_REQUIRED` | A tool needs URL-mode elicitation first; carries the elicitation list in `data`. |

`MCPDeprecationWarning` subclasses `UserWarning`, not `DeprecationWarning`, so Python shows it by default. The comment cites the well-known argument that `DeprecationWarning` is hidden from users.

### The request clock: timeouts that wait for people

A normal `anyio.fail_after` counts wall-clock time. But an MCP request may spend most of its time waiting for a human to approve a tool call or answer an elicitation. `RequestClock` splits the timeout into a *budget* of seconds that is only spent while the clock runs:

- The clock is created in `request_clock(timeout)` around an `anyio.CancelScope`, with the scope's deadline left at infinity.
- `start()` (called after the request is written) sets the deadline to now plus the budget.
- `pause()` saves the remaining budget and sets the deadline to infinity; `resume()` sets a new deadline from the saved budget.
- `waiting_on_a_person()` is the context manager that pauses and resumes. It is a no-op when no clock is in the context.
- On exit, a caught cancel raises `TimeoutError`.

```mermaid
sequenceDiagram
    participant C as Caller
    participant D as JSONRPCDispatcher
    participant S as Peer server
    participant U as User
    C->>D: send_raw_request(timeout=60)
    D->>S: JSONRPCRequest (write, off the clock)
    D->>D: clock.start(): deadline = now + 60
    S->>S: handler needs input
    S->>U: elicit question
    Note over D: waiting_on_a_person(): deadline = infinity
    U-->>S: answer after 10 minutes
    Note over D: clock.resume(): deadline = now + remaining budget
    S-->>D: JSONRPCResponse
    D-->>C: result
```

The clock lives in a `ContextVar`, so code far below the caller can find it. HTTP transports run each outgoing message in its sender's context, which is how the contextvar travels into the server handler.

### Middleware: intercept sends, not the wire

`_middleware.py` defines a small onion around outgoing messages.

- `MCPMessage` is a frozen dataclass: `method`, `params` (wire names), `is_notification`, and `context` (the `ClientSession` on a client, `ServerRequestContext` on a server). Middleware cannot change `method`; `check_method_unchanged` enforces that.
- `SendMiddleware` is `async (message, call_next) -> BaseModel | dict | None`.
- `send_through(layers, method, params, write, is_notification=False)` runs the first middleware with a `call_next` that recurses into the rest and finally calls `write`.
- Two methods, `notifications/subscriptions/acknowledged` and `notifications/cancelled`, are never dropped: if middleware swallows them, `send_through` calls `call_next` anyway. Otherwise a client could wait forever for a subscription that ended.
- `run_filters(filters, context, notification)` is the inbound mirror. It runs filters last-first; any filter may return `None` to drop a notification, except the never-dropped two. Exceptions are logged and treated as "drop", because this runs in the receive loop where an exception would close the connection.

### OpenTelemetry

`send_span(method, params)` opens a client span named `MCP send <method> <target>`, where target is `params["name"]` when present. It records the response when the span ends: an `ErrorData` sets `error.type` and the RPC status code, and a `tools/call` result with `isError` marks the span failed. `inject_trace_context(meta)` puts W3C trace context into `_meta`, and `extract_trace_context(meta)` reads it back, returning `None` when the carrier is absent or carries no valid `traceparent` (so the span nests under the ambient one instead of being orphaned).

### HTTP client and redirects

`create_mcp_http_client` builds an `httpx2.AsyncClient` with a 30 s timeout and a 300 s read timeout, because a server may hold an SSE stream open. It does *not* enable redirect following. The transports follow redirects themselves with `stream_within_origin`, and only while the redirect stays on the request's origin (same scheme, host, port, or an http→https upgrade on default ports) and keeps the method and body. The reason is security: headers, auth and body were configured for one endpoint, and following a redirect elsewhere would leak them. `next_request_within_origin` is the decision function; `request_within_origin` and `sse_within_origin` are the same policy for non-streaming requests and SSE.

`RedirectAwareAuth` applies the same policy inside an `httpx2.Auth` flow: the extra requests an auth flow makes (metadata discovery, registration, token) would otherwise follow no redirect at all, because the transport set `follow_redirects=False` on the whole call. It follows accepted redirects up to five times and copies the user agent onto those requests.

### URI templates: expand and match

`UriTemplate` implements RFC 6570 for both directions. Expansion is the specified direction. Matching is the inverse, and MCP needs it: a resource template like `file://docs/{+path}` must route a concrete `file://docs/a/b.txt` to a handler and bind `path = "a/b.txt"`. RFC 6570 does not define matching.

The implementation uses a two-ended linear scan with no backtracking: O(n·v) for a URI of length n and v variables. The parser rejects ambiguity up front:

- At most one multi-segment variable (`{+var}`, `{#var}`, or an explode-modified `{/var*}`, `{.var*}`, `{;var*}`).
- No two adjacent variables without a literal between them, unless an operator supplies its own lead character (`{+path}{.ext}` is fine, `{+path}{ext}` is not).

Bounded variables before the greedy one match lazily; those after match greedily. A trailing `{?...}` / `{&...}` run is matched as an order-agnostic, partial query string: extra parameters are ignored and missing ones are simply absent from the result (`query_variable_names` names those optional ones).

Limits guard against resource exhaustion: 8 192 characters per template, 256 variables, 65 536 characters per matched URI, all overridable.

Levels 1-3 are fully supported, plus Level 4 explode for path-like operators. The prefix modifier (`{var:N}`) and query explode (`{?var*}`) are not.

### Path security

Extracting `{+path}` from a URI and passing it to `open()` is a directory traversal waiting to happen. `path_security.py` gives three layers:

- `contains_path_traversal(value)`: a base-free component check. `..` as a standalone segment (either slash style) escapes; `a/../b` does not; `1.0..2.0` does not.
- `is_absolute_path(value)`: POSIX, Windows drive-absolute and drive-relative, UNC. It matters because `Path("/data") / "/etc/passwd"` silently discards the base.
- `safe_join(base, *parts)`: resolves the joined path and checks containment in the resolved base. It rejects null bytes and absolute parts with a clear `PathEscapeError`, and catches symlink escapes that the string checks cannot. The docstring notes the check is point-in-time: a directory swapped for a symlink afterwards is not re-checked, so concurrent trees need `O_NOFOLLOW` too.

### Tool names, subscriptions, display names, extensions

- `validate_tool_name(name)` follows SEP-986: 1-128 characters from `A-Za-z0-9._-`. Spaces, commas, leading/trailing dashes or dots are warnings, not failures. `validate_and_warn_tool_name` logs them and returns validity.
- `shared/subscriptions.py` is the typed vocabulary of `subscriptions/listen` (SEP-2575): four frozen event dataclasses, `event_to_notification` (server direction), `event_from_wire` (client direction, from a raw dict), and `event_matches` (the shared admission predicate against the acknowledged filter). `LISTEN_STREAM_METHODS` lists the methods that ride these streams.
- `get_display_name(obj)` picks a human label: for tools `title > annotations.title > name`, for other objects `title > name`.
- `validate_extension_identifier` enforces the `vendor-prefix/name` grammar (reverse-DNS prefix required) from SEP-2133. `start_extensions` checks each extension's required extensions and capabilities, then tells every extension what is registered.

### OAuth models and helpers

`auth.py` holds the pydantic models shared by client and server:

| Model | Spec | Point |
|---|---|---|
| `OAuthToken` | RFC 6749 §5.1 | Access/refresh token, normalized `Bearer`, optional `bound_issuer` / `bound_client_id` so a stored refresh token is never sent to another AS (SEP-2352). |
| `OAuthClientMetadata` | RFC 7591 §2 | What a client sends when it registers: redirect URIs, token auth method, grant types, `application_type`. |
| `OAuthClientInformationFull` | RFC 7591 §3.2.1 | The AS's record of that client. Tolerates echoed placeholders (`null`, `""`) as omitted, validates scope and redirect URI. |
| `OAuthMetadata` | RFC 8414 §2 | AS metadata: issuer, authorization/token endpoints, capabilities. |
| `ProtectedResourceMetadata` | RFC 9728 §2 | Resource metadata: the resource, its authorization servers, scopes. |

The models use `_FailFastModel`, which enables fail-fast validation for collections, and `url_preserve_empty_path` so `https://host` and `https://host/` are not silently rewritten.

`auth_utils.py` adds the OAuth plumbing: `resource_url_from_server_url` builds the RFC 8707 resource indicator (lowercased scheme/host, no fragment), `check_resource_allowed` does hierarchical matching of a requested resource against a configured one, and `calculate_token_expiry` turns `expires_in` into a timestamp (accepting a string, because some servers send one).

### Context-carrying memory streams

`anyio` memory streams do not carry `contextvars.Context` across tasks. `ContextSendStream.send()` snapshots `contextvars.copy_context()` and sends `(context, item)`; `ContextReceiveStream.receive()` stores the sender's context in `last_context` and returns the item. The iteration interface is unchanged, so the wrappers are duck-type compatible with anyio streams. `JSONRPCDispatcher` reads `last_context` and uses `ctx.run(...)` to spawn handlers in the sender's context, which is how ASGI middleware's auth and OTel contextvars reach user handlers.

`memory.py` builds two such pairs for a client/server connection, yielding `(client_streams, server_streams)`. It closes all four streams on exit and calls `resync_tracer()` afterwards.

## Key data structures

| Type | Module | Fields | Role |
|---|---|---|---|
| `BaseContext[TransportT]` | `context.py` | `_dctx`, `_meta` | User-facing per-request context. |
| `TransportContext` | `transport_context.py` | `kind`, `can_send_request`, `headers` | Frozen transport facts. |
| `SessionMessage` | `message.py` | `message`, `metadata` | Wire message plus metadata. |
| `ClientMessageMetadata` | `message.py` | `resumption_token`, `on_resumption_token_update`, `headers` | Client hints. |
| `ServerMessageMetadata` | `message.py` | `related_request_id`, `request_context`, `close_sse_stream`, `close_standalone_sse_stream`, `on_request_unanswered`, `can_send_request` | Server hints. |
| `MCPError` | `exceptions.py` | `error: ErrorData` | The one error type at the MCP boundary. |
| `RequestClock` | `_request_clock.py` | `_budget`, `_scope`, `_pauses`, `abandoned` | Pausable timeout. |
| `UriTemplate` | `uri_template.py` | `template`, `_parts`, `_variables`, `_prefix`, `_greedy`, `_suffix`, `_query_variables` | Parsed template, immutable and hashable. |
| `OAuthToken` | `auth.py` | `access_token`, `token_type`, `expires_in`, `scope`, `refresh_token`, `bound_issuer`, `bound_client_id` | Stored token. |
| `OAuthClientInformationFull` | `auth.py` | registration metadata plus `client_id`, `client_secret`, `issuer` | Registered client record. |
| `OAuthMetadata` | `auth.py` | `issuer`, `authorization_endpoint`, `token_endpoint`, ... | AS metadata. |
| `ProtectedResourceMetadata` | `auth.py` | `resource`, `authorization_servers`, ... | Resource metadata. |
| `MCPMessage[ContextT]` | `_middleware.py` | `method`, `params`, `is_notification`, `context` | Middleware envelope. |

## Pseudocode

`safe_join`, simplified from `path_security.py`:

```python
def safe_join(base, *parts):
    base = Path(base).resolve()
    for part in parts:
        if "\0" in part:
            raise PathEscapeError("null byte")
        if is_absolute_path(part):          # POSIX, drive, UNC
            raise PathEscapeError("absolute part")
    target = base.joinpath(*parts).resolve()   # resolves symlinks
    ancestor = target.parents[len(target.parents) - len(base.parents) - 1] if target != base else target
    if ancestor != base:
        raise PathEscapeError("escapes base")
    return target
```

The pause/resume of the request clock, simplified:

```python
class RequestClock:
    def start(self):    self.resume()
    def pause(self):
        if not self._pauses:
            self._budget = self._scope.deadline - anyio.current_time()
            self._scope.deadline = math.inf
        self._pauses += 1
    def resume(self):
        self._pauses -= 1
        if not self._pauses:
            self._scope.deadline = anyio.current_time() + self._budget

@contextmanager
def waiting_on_a_person():
    clock = _clock.get()
    if clock is None:
        yield; return
    clock.pause()
    try: yield
    finally: clock.resume()
```

The middleware onion, simplified:

```python
async def send_through(layers, method, params, write, is_notification=False):
    if not layers:
        return await write(params) or {}
    (middleware, context), remaining = layers[0], layers[1:]
    forwarded = False
    async def call_next(message):
        nonlocal forwarded
        forwarded = True
        check_method_unchanged(method, message.method)
        return await send_through(remaining, method, message.params, write, is_notification)
    result = await middleware(MCPMessage(method, params or {}, is_notification, context), call_next)
    if method in NEVER_DROPPED and not forwarded:
        await call_next(message)
    return dump_payload(result)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `timeout` | `request_clock(timeout)`, `CallOptions["timeout"]` | Seconds of *peer* time, not wall time. |
| `max_length`, `max_variables` | `UriTemplate.parse(...)` | Template resource limits (defaults 8192 / 256). |
| `max_uri_length` | `UriTemplate.match(...)` | URI resource limit (default 65536). |
| `MCP_DEFAULT_TIMEOUT`, `MCP_DEFAULT_SSE_READ_TIMEOUT` | `_httpx_utils.py` | 30 s general, 300 s read for SSE. |
| `_AUTH_REDIRECT_LIMIT` | `_httpx_utils.py` | Redirects an auth flow may follow (5). |
| `NO_INTERACTIVE_LOGIN`, `SERVER_URL_EXTENSION` | `_httpx_utils.py` | httpx2 request extensions used by the OAuth client. |
| `max_event_size` | `sse_within_origin(...)` | SSE event size cap (1 MiB default). |
| `exempt_params` / `security` | `MCPServer.resource(...)`, `ResourceSecurity` | Which template params skip path checks (see §09). |

## How it connects

- **To §03:** `BaseContext` wraps the `DispatchContext` the dispatch engine builds; `_middleware`, `_otel` and `_request_clock` are used directly by `JSONRPCDispatcher` and by `ClientSession`/`Connection`.
- **To §05 and §08:** both session layers import `MCPError`, `BaseContext`, `ClientPeer`, the stream protocols and the context streams.
- **To §06:** the HTTP transports use `_httpx_utils` for their clients and redirect policy.
- **To §07:** the OAuth client uses the models in `auth.py`, the URL helpers in `auth_utils.py`, and `RedirectAwareAuth`.
- **To §09:** `MCPServer` uses `UriTemplate` to route resources, `path_security` for `security=`, `tool_name_validation` on registration, and `_callable_inspection` to decide how to call a user function.
- **To §10:** the Streamable HTTP server uses `_httpx_utils`-style origin logic and the inbound header helpers from §03.

## Not confirmed

- The `UriTemplate` docstring says there is no input that produces superpolynomial time. I read the scan and the parse-time ambiguity checks, but I ran no adversarial timing test of my own, so the complexity claim rests on the docstring and the code structure.
- `OAuthToken.__setstate__` exists for unpickling tokens written by 2.3 or earlier. I did not verify that a token pickled by those versions actually round-trips.
