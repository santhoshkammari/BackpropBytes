# 05. The client and the client session

> Scope: `src/mcp/client/client.py`, `session.py`, `_input_required.py`, `_probe.py`, `_memory.py`, `_transport.py`, `_message_kind.py`, `context.py`, `caching.py`, `subscriptions.py`, `extension.py`, `_middleware.py`, and the in-memory `InMemoryTransport`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph TOP["Client (client.py): one object, four server shapes"]
        SPEC["server= URL | StdioServerParameters | Transport | Server/MCPServer"]
        CONN["connector resolved in __post_init__"]
    end
    subgraph TRANSPORT["Transport layer"]
        HTTP["streamable_http_client (URL, optional auth)"]
        STDIO["stdio_client (subprocess)"]
        INPROC["InMemoryTransport (legacy in-process)"]
        DIRECT["DirectDispatcher pair (modern in-process)"]
    end
    subgraph SESSION["ClientSession (session.py)"]
        DISP["JSONRPCDispatcher or DirectDispatcher"]
        STAMP["_stamp: handshake headers or modern per-request envelope"]
        MW["middleware chain"]
        TYPED["typed methods: call_tool, read_resource, get_prompt, list_*"]
        CALLBACKS["callbacks: sampling, elicitation, roots, logging, message_handler"]
    end
    SPEC --> CONN
    CONN --> HTTP
    CONN --> STDIO
    CONN --> INPROC
    CONN --> DIRECT
    HTTP --> DISP
    STDIO --> DISP
    INPROC --> DISP
    DIRECT --> DISP
    DISP --> TYPED
    STAMP --> TYPED
    MW --> TYPED
    DISP --> CALLBACKS
```

There are two client layers. `ClientSession` is the MCP layer over a dispatcher: it validates messages, stamps the protocol version, runs the handshake, and offers typed methods. `Client` is the developer-facing wrapper that decides which transport to build, negotiates the protocol era, and adds the features that sit above a single session (response caching, extension folding, the multi-round-trip driver).

The split matters because both halves are usable alone. Tests and advanced users take `ClientSession` directly; application code takes `Client`.

## What this part does

**What goes in:** a way to reach a server (a URL, a subprocess spec, a transport context manager, or a server object for in-process use), plus callbacks for the server-to-client requests and notifications.

**What comes out:**
- A connected `Client` whose `.session` is a negotiated `ClientSession`.
- `client.protocol_version`, `.server_info`, `.server_capabilities`, `.instructions` after `async with`.
- Typed calls: `call_tool`, `list_tools`, `read_resource`, `list_resources`, `get_prompt`, `list_prompts`, `complete`, `listen`, and `request` / `notify` for custom `Method`s.
- For the session: the answer to every inbound server request (via callbacks) and the routing of every inbound notification.

**The negotiation problem:** a server may be from the handshake era (up to 2025-11-25) or the modern era (2026-07-28). `Client` hides that difference in `mode="auto"` by probing and falling back.

## File map

| Path | One line |
|---|---|
| `client/client.py` | `Client` dataclass: transport selection, negotiation, response cache, extension folding, typed convenience methods, input-required driving. |
| `client/session.py` | `ClientSession`: the MCP layer over a `Dispatcher`; handshake, stamping, typed requests, inbound request/notification routing. |
| `client/_probe.py` | `negotiate_auto()`: the `mode="auto"` era policy (probe, fall back, re-probe once). |
| `client/_input_required.py` | SEP-2322 retry driver for `InputRequiredResult`, with round cap and backoff. |
| `client/_memory.py` | `InMemoryTransport`: runs a `Server` over memory streams for the legacy in-process path. |
| `client/_transport.py` | The `Transport` protocol: an async context manager yielding read/write streams. |
| `client/_message_kind.py` | Small helpers that classify inbound message shapes. |
| `client/context.py` | `ClientContext`, an alias of `BaseContext` (§04). |
| `client/caching.py` | `CacheKey`, `CacheEntry`, `CacheConfig`, `CacheMode`, `ResponseCacheStore`, `InMemoryResponseCacheStore`, `ClientResponseCache`. |
| `client/subscriptions.py` | `Subscription`, `ListenRoute`, `listen()`: the client side of `subscriptions/listen`. |
| `client/extension.py` | `ClientExtension`, `ResultClaim`, `NotificationBinding`, `ClaimContext`, `advertise()`. |
| `client/_middleware.py` | Client middleware types and `NotificationFilter`. |

## How it works, step by step

### Client construction: one field, four worlds

`Client` is a dataclass whose only required field is `server`, typed as `Server | MCPServer | Transport | StdioServerParameters | str`. `__post_init__` validates `mode` and resolves a *connector*, a closure that will enter whatever transport is needed on an `AsyncExitStack` and return a `Dispatcher`.

| `server` value | Connector | Dispatcher |
|---|---|---|
| URL string | `streamable_http_client(url)`; with `auth=`, an `httpx2` client built by `create_mcp_http_client(auth=auth)` | `JSONRPCDispatcher` over the HTTP streams |
| `StdioServerParameters` | `stdio_client(params)` | `JSONRPCDispatcher` |
| Any `Transport` | the transport itself | `JSONRPCDispatcher` |
| `Server` or `MCPServer` | in-process | `JSONRPCDispatcher` over `InMemoryTransport` in `mode="legacy"`, else a `DirectDispatcher` pair |

`MCPServer` is unwrapped to its low-level `Server` (`_lowlevel_server`) before the decision.

Two validation rules live here. `auth=` requires a URL: with a transport, you set auth on that transport's HTTP client. `keep_open_on_network_error=` cannot be applied to an existing transport; pass it to `streamable_http_client` instead.

The in-process path is worth reading for what it says about the architecture. In legacy mode, `InMemoryTransport` creates two memory stream pairs, runs `server.run(...)` in a background task, and yields the client ends. On exit it closes the write streams (an EOF), waits up to two seconds for the server to finish, and only then cancels. The comment explains why: an unconditional cancel uses `coro.throw()`, which on CPython 3.11 loses trace events and desyncs coverage. In modern mode there are no streams at all: the client and server dispatchers are wired directly, and `_serve_inproc` registers `modern_on_request` / `modern_on_notify` from `mcp.server.runner` on the server side.

### Negotiation: auto, legacy, or a pin

`mode` is `"auto"` (default), `"legacy"`, or a modern protocol version string. `__post_init__` rejects a handshake-era version with a pointed hint: use `mode="legacy"`.

`negotiate_auto(session)` in `_probe.py` is a *denylist*, not an allowlist:

```mermaid
flowchart TD
    START["Client __aenter__ with mode=auto"] --> PROBE["send server/discover at 2026-07-28"]
    PROBE -->|"success, supported_versions has a modern version"| ADOPT["session.adopt(result)"]
    PROBE -->|"success, but no modern version"| INIT["session.initialize()"]
    PROBE -->|"-32022 with mutual modern version, first attempt"| REPROBE["re-probe at the mutual version"]
    PROBE -->|"-32022, modern-only and disjoint"| FAIL["raise MCPError"]
    PROBE -->|"any other MCPError"| INIT
    PROBE -->|"network error or other exception"| RAISE["propagate"]
    INIT -->|"-32022, first attempt, mutual version"| REPROBE
    INIT -->|"other error"| RAISE
    REPROBE --> ADOPT
```

The policy in words: every `MCPError` from the probe means "try the handshake", except `-32022` when the server's `supported` list is modern-only and shares nothing with the client (a real incompatibility). A `ConnectionClosedError` with a network cause is never an era verdict. A discover result that parses but advertises no modern version is an explicit legacy advertisement, and the code falls back. The fallback handshake itself can answer `-32022` (a probe that timed out client-side but succeeded on a slow server, which then locked the connection modern); that is modern evidence, so the client re-probes once at a mutual version.

A successful `adopt()` sets the negotiated version and the per-session state. A version pin sends nothing: `__aenter__` calls `session.adopt(prior_discover or _synthesize_discover(mode))`. The synthesized result has one supported version, empty capabilities, `ttl_ms=0`, and `cache_scope="public"`.

### Client lifecycle

`__aenter__` does four things in order:

1. Reject re-entry and start extensions (`start_extensions` checks each extension's required extensions and capabilities).
2. Enter an `AsyncExitStack` with `ungroup_per_request_error()` first, so it exits after every task group.
3. Build the session (`_build_session`), enter it, and negotiate (`initialize`, `negotiate_auto`, or `adopt`).
4. Only after negotiation succeeds, assign `self._session` and detach the exit stack with `pop_all()`.

That ordering is the contract behind the `session` property: if `_session` is not None, the protocol version and capabilities are populated. A failed handshake unwinds the transport through the local stack. `server_info` stays optional even when connected, because a 2026-era server may not identify itself.

### ClientSession: stamping every request

`ClientSession.__init__` takes either a stream pair or a pre-built `dispatcher=` (not both). With a stream pair it builds a `JSONRPCDispatcher`. It also:

- Turns on `_send_exception_text` for the JSON-RPC dispatcher, so a raising callback answers with code 0 and the exception text.
- Folds `middleware` entries: send middleware go into `self._layers`, `NotificationFilter` entries replace the dispatcher's `notify_filter` with `run_filters(filters, self)`.
- Indexes extension claims and notification bindings, rejecting duplicates.
- Builds the `tools/call` result adapter from active claims.

The `_stamp` function is the version policy in one place. Before negotiation it is `_preconnect_stamp`, which only marks `initialize` and `server/discover` as non-cancellable. After `adopt()`:

| Negotiated era | Stamp |
|---|---|
| Handshake | `_make_handshake_stamp(version)`: put `Mcp-Protocol-Version` in the request headers. |
| Modern | `_make_modern_stamp(version, client_info, capabilities)`: put the protocol version, client info and capabilities in `params._meta`, and `Mcp-Protocol-Version` / `Mcp-Method` in the headers. |

The modern stamp writes the per-request envelope that `classify_inbound_request` (§03) validates on the server. It also leaves `cancel_on_abandon` at the dispatcher default, because on the 2026 wire the abandon signal is closing the request stream, not a `notifications/cancelled` message.

### The handshake

`initialize()` is memoized by `_initialize_result`. It sends `InitializeRequest` with `protocol_version=LATEST_HANDSHAKE_VERSION` (2025-11-25), the capability ad from `_build_capabilities`, and the client info. It then checks the server's answer is one of `HANDSHAKE_PROTOCOL_VERSIONS` (a RuntimeError otherwise), calls `adopt(result)`, and sends `InitializedNotification`.

`_build_capabilities(version)` advertises only what the session can actually answer:

- `sampling` if a non-default sampling callback was given, with optional sub-capabilities.
- `elicitation` if a non-default elicitation callback was given; the declared modes come from `elicitation_capabilities`, defaulting to form plus URL.
- `roots` with `list_changed=True` if a non-default roots callback was given.
- `extensions` from the folded extension ads, minus any extension whose claims are all inactive at this version, so the client never advertises a result shape it would reject.

### adopt(): the one state transition

`adopt(result)` accepts either `InitializeResult` or `DiscoverResult` and normalizes both:

- For a discover result it intersects the server's `supported_versions` with the client's `MODERN_PROTOCOL_VERSIONS`, takes the newest mutual one, or raises RuntimeError if there is none.
- It sets the matching stamp, stores the result, and clears the opposite slot, so at most one of `initialize_result` / `discover_result` is ever set.
- It sets `_negotiated_version`, re-activates extension result claims for that version, rebuilds the `tools/call` adapter, and warns if a notification binding names a method the core protocol already defines (it would never fire).

`server_info` follows the same split: on a modern connection it is the optional `_meta` `serverInfo` stamp, parsed once at adopt; malformed reads as absent, because the spec says the stamp is display-only.

### The request path

Every typed method ends in `send_request(request, result_type)`, which dumps the request to wire JSON and calls `_request_raw`:

1. `self._stamp(data, opts)` mutates the outgoing dict and options.
2. Timeout, progress callback and resumption hints are copied into `CallOptions`.
3. `write()` merges the header hints from `_headers_for_params` and calls `dispatcher.send_raw_request`.
4. `_run_middleware` passes the message through the middleware onion. When the dispatcher is a `JSONRPCDispatcher` and there are layers, it opens the OTel send span *before* the middleware, so middleware runs inside it.
5. The raw result is clamped (`ttlMs` floored at 0), validated against the negotiated version (`validate_server_result`), and stripped of fields that a newer revision declares but this version does not (for example 2026 cache hints on a pre-2026 session). Without that strip, the version-free result model would apply the newer revision's constraints.

Header emission is modern-only. For `tools/call`, `prompts/get` and `resources/read`, `Mcp-Name` carries the named parameter (tool name, prompt name, resource URI), base64-wrapped when needed. For `tools/call` the session also mirrors `x-mcp-header`-annotated arguments into `Mcp-Param-*` headers, using the map cached by the last `tools/list`.

### Tool listings and result validation

`list_tools()` is not a plain passthrough. `_absorb_tool_listing`:

- On a modern connection, drops any tool whose `x-mcp-header` annotation is invalid (the spec says clients MUST), and caches the argument-to-header map for the rest.
- Caches each tool's output schema, evicting the compiled validator when the schema changed (compared as JSON, not Python equality, because `True == 1` in Python but not in JSON).
- On a complete, cursorless listing, prunes all per-tool state down to the listed names.

`call_tool()` then validates a successful result against the output schema: `validate_tool_result` lazily calls `list_tools` if the tool is unknown, compiles a `jsonschema` validator once per schema (compiling costs about 60 times validating), and raises RuntimeError with the best-match error if structured content is missing or wrong. `validate_tool_results=False` turns this off, including the extra listing.

### Server-initiated requests and notifications

`_on_request(dctx, method, params)` serves the legacy server→client channel:

- Parse the method at the negotiated version with `parse_server_request`; unknown methods become `METHOD_NOT_FOUND`.
- `ping` is answered with `EmptyResult` without building a context.
- Everything else builds a `ClientRequestContext(session, request_id, meta)` and goes through `dispatch_input_request`, which routes `CreateMessageRequest` → sampling callback, `ElicitRequest` → elicitation callback (refusing an undeclared mode with `INVALID_PARAMS`), `ListRootsRequest` → roots callback.
- The callback's result is validated as `ClientResult | ErrorData`; an `ErrorData` is raised as `MCPError`; the dumped result is checked against the version's wire schema before returning.

`_on_notify` routes notifications:

- Parse at the negotiated version. Unknown core methods fall through to extension `notification_bindings`, which enqueue into a bounded FIFO (256); when full, the oldest event is dropped and a warning is logged.
- `notifications/cancelled` is never surfaced: the dispatcher already applied it.
- `LoggingMessageNotification` goes to the logging callback first, then `message_handler`.
- Exceptions are contained here, not in the dispatcher, because a `DirectDispatcher` awaits this handler inline in the peer's `notify()` call.

`_intercept_notification` runs synchronously on the receive path for `subscriptions/listen` demultiplexing. It must run there, not in the spawned handler, so bookkeeping advances in wire order with the listen result: an acknowledged frame updates the route's honored filter and is consumed; an event frame is delivered to the route and still tees to the normal path.

### The listen stream

`Client.listen(...)` returns an async context manager around `Subscription`. Entering it registers a `ListenRoute` keyed by a caller-minted request id *before* sending `subscriptions/listen`, waits for the acknowledgement, and exposes `sub.honored` (the server may honor a subset of the filter). Iterating yields typed events. A graceful close ends the loop; an abrupt drop raises `SubscriptionLost`. There is no replay, so the consumer re-listens and refetches.

### Response caching

`CacheConfig` controls the SEP-2549 cache for the four cacheable list/read verbs. The default is an in-memory store that honors server `ttlMs` / `cacheScope` hints. `ClientResponseCache` is keyed by method plus a parameter key, partitioned by an `arm_id` that is a SHA-256 of the target identity (the URL with userinfo stripped, or a random per-client id for in-process servers, or `CacheConfig.target_id`). Credentials never enter the key material.

`_cached_fetch` implements the policy:

- No cache, or `cache_mode="bypass"` → send.
- A request carrying `meta` and `cache_mode="use"` → refresh, because meta expects a wire request.
- A cursor page → skip the cache, but evict the method if the server answers `INVALID_PARAMS` (an expired cursor means the listing changed).
- `use` → serve a private deep copy if fresh; `absorb` re-applies session-derived state to a served `tools/list` hit.
- Otherwise capture a generation, send, and write the result if the generation is still current.

Adding middleware disables the default cache (middleware can make a result depend on something outside the key). A `CacheConfig` passed explicitly re-enables it.

`listen()` installs an eviction barrier when a cache exists, so an event's cache eviction finishes before the consumer refetches.

### Extensions, folded once

`Client.extensions` is a sequence of `ClientExtension` instances (the mapping form was replaced). `_fold_extensions` validates each identifier against the reverse-DNS grammar, rejects duplicate identifiers, duplicate result tags, and duplicate notification methods, and collects four things: the capability ad, the result claims, the notification bindings, and middleware layers. `advertise(identifier, settings)` is the ad-only shortcut. `Client.extension(SomeExtension)` returns the extension's typed API, calling its `bind(client)` once and caching the result.

### The multi-round-trip driver

Since 2026-07-28 there is no server-initiated channel. A server that needs input mid-call returns `InputRequiredResult` with a map of `input_requests` and an opaque `request_state`. `run_input_required_driver` in `_input_required.py` resolves it:

```python
current = first
while isinstance(current, InputRequiredResult):
    rounds += 1
    if rounds > max_rounds: raise InputRequiredRoundsExceededError(max_rounds)
    if current.input_requests:
        responses = await dispatch_all(current.input_requests)   # concurrent, first error cancels
    else:
        await anyio.sleep(state_only_delay)                      # 50 ms doubling to 250 ms
        responses = None
    current = await retry(responses, current.request_state)
return current
```

`Client` builds the two closures: `dispatch` routes each embedded request through `session.dispatch_input_request`, the same callback table as the legacy path, so both eras behave identically; `retry` re-issues the original call with the responses and the latest state. The default cap is 10 rounds. A callback that returns `ErrorData` aborts the loop as `MCPError`; a state-only result backs off instead of spinning.

`Client.call_tool` also handles a modern `HEADER_MISMATCH`: it re-lists the tool (capped pagination walk) and resends once.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `Client` | `client.py` | `server`, `mode`, `prior_discover`, callbacks, `cache`, `extensions`, `middleware`, `input_required_max_rounds`, `validate_tool_results` | The user-facing client. |
| `ClientSession` | `session.py` | `_dispatcher`, `_stamp`, `_negotiated_version`, `_initialize_result`, `_discover_result`, `_active_claims`, `_tool_output_schemas` | The MCP layer. |
| `ClientRequestContext` | `session.py` | `session`, `request_id`, `meta` | What a server-request callback sees. |
| `_FoldedExtensions` | `client.py` | `ad`, `claims`, `bindings`, `by_model`, `middleware` | Extension contributions, flattened once. |
| `CacheConfig` | `caching.py` | `store`, `partition`, `target_id`, `default_ttl_ms`, `clock`, `share_public` | Cache policy. |
| `ClientResponseCache` | `caching.py` | `store`, `arm_id`, `partition`, `negotiated_version` | The cache itself. |
| `Subscription` | `subscriptions.py` | route, honored filter | Client side of a listen stream. |
| `ResultClaim` | `extension.py` | `result_type`, `model`, `protocol_versions`, `resolve` | An extension's claim on a result tag. |
| `NotificationBinding` | `extension.py` | `method`, `params_type`, `handler` | An extension's observer for one notification. |
| `InputRequiredResult` | `mcp_types` | `input_requests`, `request_state` | The modern way a server asks for input. |

## Pseudocode

`Client.__aenter__`, simplified:

```python
async def __aenter__(self):
    if self._entered: raise RuntimeError("already entered")
    self._entered = True
    self._start_extensions()
    async with AsyncExitStack() as stack:
        stack.enter_context(ungroup_per_request_error())   # exits after every task group
        session = await self._build_session(stack)          # enters transport, builds ClientSession
        session = await stack.enter_async_context(session)
        if self.mode == "legacy":
            await session.initialize()
        elif self.mode == "auto":
            await negotiate_auto(session)
        else:
            session.adopt(self.prior_discover or synthesize_discover(self.mode))
        self._session = session
        self._exit_stack = stack.pop_all()
        return self
```

`_request_raw`, simplified:

```python
async def _request_raw(self, data, name_param, timeout, progress, metadata):
    opts = {}
    self._stamp(data, opts)                       # headers or _meta envelope
    if timeout is not None: opts["timeout"] = timeout
    if progress is not None: opts["on_progress"] = progress
    async def write(method, params, opts):
        headers = opts.get("headers", {}) | self._headers_for_params(data, params, name_param)
        return await self._dispatcher.send_raw_request(method, params, {**opts, "headers": headers})
    raw = await self._run_middleware(data["method"], data.get("params"), opts, write)
    clamp_ttl(raw)
    version = self._negotiated_version or "2025-11-25"
    try: validate_server_result(data["method"], version, raw)
    except KeyError: pass
    return strip_fields_from_later_revisions(raw, data["method"], version)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `mode` | `Client(...)` | `"auto"`, `"legacy"`, or a modern version pin. |
| `prior_discover` | `Client(...)` | Reuse a saved `DiscoverResult` with a pin: zero negotiation round trips. |
| `read_timeout_seconds` | `Client(...)`, `ClientSession(...)` | Default per-request timeout. |
| `raise_exceptions` | `Client(...)` | In-process only: chain the original handler exception as `__cause__`. |
| `keep_open_on_network_error` | `Client(...)` | URL only: keep the client open after a network error. |
| `auth` | `Client(...)` | An `httpx2.Auth` for URL connections (see §07). |
| `cache` | `Client(...)` | `CacheConfig`, or `None` to disable. Default is an in-memory store. |
| `middleware` | `Client(...)` | Outermost middleware; adding it disables the default cache. |
| `extensions` | `Client(...)` | Sequence of `ClientExtension`. |
| `input_required_max_rounds` | `Client(...)` | Cap on `InputRequiredResult` rounds (default 10). |
| `validate_tool_results` | `Client(...)` | Check successful tool results against output schemas (default True). |
| `log_level` | `Client(...)` | Opt in to 2026 log notifications; per-request `_meta` can override. |
| `sampling_capabilities`, `elicitation_capabilities` | `Client(...)` | Narrow what is advertised alongside a callback. |
| `allow_input_required`, `allow_claimed` | `ClientSession.call_tool(...)` | Return the intermediate shapes instead of raising. |
| `cache_mode` | cacheable verbs | `"use"`, `"refresh"`, `"bypass"`. |
| `max_rounds` | `run_input_required_driver(...)` | The driver's own cap. |

## How it connects

- **To §03:** `ClientSession` is a thin typed layer over `JSONRPCDispatcher` (or `DirectDispatcher`); all correlation, cancellation and timeouts live there.
- **To §06:** `Client` picks the transport from its `server` field; `stdio_client`, `streamable_http_client` and `sse_client` are the context managers it composes.
- **To §07:** `auth=` is an `httpx2.Auth`, usually the OAuth provider from `mcp.client.oauth`.
- **To §08 / §09:** the server side of an in-process connection is the low-level `Server` or the `MCPServer` wrapper; the modern in-process path uses `mcp.server.runner`.
- **To §13:** `ClientExtension`, `ResultClaim` and `NotificationBinding` are the client half of the extension system.

## Not confirmed

- The response cache's interaction with `listen()` eviction is described from the code and docstrings. I did not run a race test to confirm the ordering guarantee.
- `_message_kind.py` and `client/context.py` are small helper modules; I read them in outline but they add no behavior beyond what is described above.
