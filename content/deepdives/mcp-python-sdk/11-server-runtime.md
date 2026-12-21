# 11. Server runtime: middleware, extensions, subscriptions and sealed state

> Scope: `src/mcp/server/_middleware.py`, `_method_middleware.py`, `_otel.py`, `_extensions.py`, `_apply_extensions.py`, `extension.py`, `_lifespan.py`, `subscriptions.py`, `request_state.py`, `apps.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    REQ["inbound request"] --> KERNEL["ServerRunner._on_request"]
    KERNEL --> MW["middleware chain"]
    MW --> OTel["OpenTelemetryMiddleware"]
    OTel --> RS["RequestStateBoundary (unseal)"]
    RS --> USER["user middleware"]
    USER --> LAYER["extension middleware layers"]
    LAYER --> WRAP["handler wrappers: startup, version check, resources, tool interceptors"]
    WRAP --> H["the handler"]
    H --> OUT["_serialize + outbound envelope pass"]
    OUT --> RS2["RequestStateBoundary (seal)"]
    RS2 --> WIRE["JSON-RPC result"]
    H -.->|"subscriptions/listen"| BUS["SubscriptionBus"]
    BUS -.->|"events"| H
    EXT["Extension"] --> LAYER
    EXT --> WRAP
    EXT --> LIFE["extension lifespans"]
```

This section covers the machinery around handlers rather than the handlers themselves: the middleware tiers, the extension framework, the `subscriptions/listen` stream, and the sealing of the multi-round-trip `requestState`.

## What this part does

**What goes in:** a request that already passed the transport and the dispatcher, an `Extension` list on the server, and the per-request `_meta`.

**What comes out:** a handler result that has passed through every configured layer, an extension state available to handlers, a live subscription stream, or a sealed `requestState` envelope.

**The design idea:** each concern is a composable object with the same `(ctx, call_next)` shape, so the server's behaviour is a list of layers, not a subclass hierarchy. Extensions contribute to that same list through a closed set of binding kinds, and the two pieces of state that cross a request boundary (the listen stream and `requestState`) have explicit owners.

## File map

| Path | One line |
|---|---|
| `_middleware.py` | `OutgoingMiddleware`: wraps what the server sends through `ctx.session`. |
| `_method_middleware.py` | `MethodMiddleware`: typed `on_*` hooks per core method. |
| `_otel.py` | `OpenTelemetryMiddleware`: one span per inbound message, on by default. |
| `extension.py` | `Extension`, `ToolBinding`, `ResourceBinding`, `MethodBinding`, `ResourceProvider`, tool-call interceptor composition. |
| `_extensions.py` | Turns extensions into handlers, middleware layers and lifespans on a `Server`. |
| `_apply_extensions.py` | `apply_extensions` for low-level servers (no tool manager, resource wrappers). |
| `_lifespan.py` | `combine_state` / `split_state`: how extension lifespans ride the application lifespan. |
| `subscriptions.py` | `SubscriptionBus`, `InMemorySubscriptionBus`, `ListenHandler` for `subscriptions/listen`. |
| `request_state.py` | `RequestStateSecurity`, `AESGCMRequestStateCodec`, `RequestStateBoundary`. |
| `apps.py` | The MCP Apps extension (`io.modelcontextprotocol/ui`). |

## How it works, step by step

### Three middleware tiers

All server middleware is `async (ctx, call_next)`, but they sit at different depths:

- **Context tier** (`Server.middleware`): wraps every inbound message before params are looked up. It sees `initialize`, can rewrite `ctx.method` and params, and its return value is validated and serialized by the runner. `OpenTelemetryMiddleware` is the first entry by default; `RequestStateBoundary` is appended by `MCPServer`, then user middleware.
- **Extension layers** (`Extension.middleware_layers`): run after the runner's own validation, only for messages with a known method and valid params, never `initialize`, and they cannot change `ctx.method` (`check_method_unchanged`). Each layer gets a copy of the params and must return a result that serializes like a handler's.
- **Handler wrappers** (`Server._handler_wrappers`): the innermost tier, around the handler call itself. Extensions install `_Startup`, `_VersionCheck` and one `_Layer` per middleware entry here; resources and tool interceptors are wrappers too.

`OutgoingMiddleware` is a normal context-tier middleware whose effect is on the session, not the result: it installs a send layer on `ctx.session` so every outgoing message (progress, logs, listen events, custom notifications, and pre-2026 requests) passes through a user function that may drop it. Notification sends are serialized with a lock, because an awaiting filter would otherwise reorder notifications coming from concurrent tasks. `notifications/subscriptions/acknowledged` and `notifications/cancelled` cannot be dropped: they start and end a subscription.

`MethodMiddleware` is sugar over the context tier: it maps a method to a typed hook (`on_call_tool`, `on_read_resource`, ...) with validated params and results. A subclass that defines an `on_*` method which is not a hook raises `TypeError` at class definition, because it would never run. A hook's param edits are merged into the request, keeping fields the model does not declare; its result is re-serialized for the protocol version.

### The extension framework

An `Extension` is identified by a reverse-DNS string and overrides only what it needs from a closed set:

| Contribution | Method | Consumed as |
|---|---|---|
| Settings | `settings()` | `capabilities.extensions[identifier]` |
| Tools | `tools()` | `ToolBinding` registrations (`MCPServer` only) |
| Resources | `resources()` | `ResourceBinding` registrations |
| Methods | `methods()` | `MethodBinding`: new request/notification handlers |
| Middleware | `middleware_layers()` | Extension-tier layers |
| Lifespan | `extension_lifespan()` | Entered during the server lifespan |
| Tool-call interception | `intercept_tool_call()` | Folded around `tools/call` |
| Startup hook | `on_extensions_registered()` | Called once with all settings |

```mermaid
flowchart TD
    L["application lifespan enters"] --> S["_Startup._start: dependency checks + on_extensions_registered"]
    S --> E1["extension 1 lifespan enters"]
    E1 --> E2["extension 2 lifespan enters"]
    E2 --> Y["yield combine_state(app_state, extension_states)"]
    Y --> X2["extension 2 exits"]
    X2 --> X1["extension 1 exits"]
    X1 --> XL["application lifespan exits"]
```

`MethodBinding` refuses spec-defined methods: extension methods are additive, so `tools/list` cannot be shadowed. It can also restrict a method to a set of protocol versions, enforced by `_VersionCheck` (a request at any other version is `METHOD_NOT_FOUND`). `requires_extensions` / `requires_capabilities` are checked at startup; a missing dependency raises `RuntimeError`.

`register_extensions` is transactional: it validates everything first (identifiers, duplicates, method clashes), and only then touches the server, so the server gets all extensions or none. Startup is a `_Startup` wrapper that:

- enters the application lifespan,
- calls `start_extensions` (dependency checks, `on_extensions_registered`),
- enters each extension's lifespan in order, exiting in reverse.

`combine_state` packs the application's lifespan value and the extension states into one object so the runner can hand each handler `ctx.extension_state(ext)`; `split_state` unpacks it. `_apply_extensions` (low-level servers) additionally refuses extensions that contribute tools (only `MCPServer` can run them), installs `ProvidedResources` / `StaticResources` wrappers for resource contributors, and adds the three standard resource handlers with defaults when an extension supplies resources but the server has no handler for them.

`Apps` is the worked example of an additive extension: `@apps.tool(resource_uri=...)` stamps `_meta.ui.resourceUri` on a tool, `add_html_resource` registers the HTML as a `text/html;profile=mcp-app` resource, and `tools()` refuses a tool whose bound resource is missing. `client_supports_apps(ctx)` checks both the advertised extension and the MIME type, so a UI tool can fall back to text.

### subscriptions/listen: the 2026 event stream

At 2026-07-28 there is no standing GET stream. A client opts in by sending `subscriptions/listen`, and the response to that request *is* the notification stream.

`SubscriptionBus` is the fan-out seam: `publish(event)` and `subscribe(listener) -> unsubscribe`. It carries typed `ServerEvent` values, not JSON-RPC, so a custom bus (Redis, NATS) never sees wire details. `InMemorySubscriptionBus` fans out synchronously in subscription order, isolates a raising listener, and checkpoints after each publish so listen streams can drain between events.

`ListenHandler` serves one stream per call:

```python
if len(self._streams) >= max_subscriptions: raise MCPError(INTERNAL_ERROR, "Subscription limit reached")
send, recv = memory_stream(max_buffered_events)
unsubscribe = bus.subscribe(deliver)         # before the ack, so nothing is lost
try:
    await session.send_notification(ack(honored, subscription_id=ctx.request_id))
    async for event in recv:
        await session.send_notification(event_to_notification(event, meta), related_request_id=...)
finally:
    unsubscribe(); streams.discard(send); send.close(); recv.close()
```

- The ack is the first frame and echoes only the honored subset of the requested filter.
- Every frame is tagged with the listen request's id under `_meta["io.modelcontextprotocol/subscriptionId"]`.
- Delivery is fire-and-forget: no replay, so a dropped stream is re-established by listening again and refetching.
- A slow consumer is not allowed to grow without bound: when its buffer is full, the stream is ended (slot released immediately) rather than blocking publishers.
- `close()` ends all streams gracefully, each draining its buffer and returning its final `SubscriptionsListenResult`.

### Sealed requestState

`requestState` is the opaque token that lets a multi-round-trip request (`tools/call`, `prompts/get`, `resources/read`) resume after the server asked the client for input. The spec says the server must treat the echoed value as attacker-controlled, so `RequestStateBoundary` is a context-tier middleware that seals it on the way out and verifies it on the way in:

- **Inbound:** unseal with the codec, then check the envelope claims: version, `iat` not in the future (60 s skew), `exp` not passed, method, request target and an arguments digest, audience, and principal. The payload is replaced with the plaintext before any interceptor or handler sees it. Any failure is a `-32602` with the frozen message "Invalid or expired requestState"; the reason goes only to the server log.
- **Outbound:** an `input_required` result carrying `requestState` is sealed in a fresh envelope with a new expiry.

`RequestStateSecurity` holds the policy: codec, TTL (600 s default), principal binding, audience. Exactly one of `keys=` (AES-256-GCM under HKDF-derived keys, with a rotation ring: `keys[0]` seals, all unseal) or a custom `codec=` (e.g. a KMS). `ephemeral()` is a process-local key, which is what `MCPServer` installs by default; multi-worker deployments must share keys. The default principal binding is the authenticated `(client, issuer, subject)` identity, so tokens are bound to the user who minted them; unauthenticated transports simply have no principal binding.

The envelope binds to the *request identity*, not just the method: for `resources/read` that is the URI, for the others the tool or prompt name plus a digest of the arguments. A token minted for one call cannot be replayed onto another.

The envelope claims, and what the boundary checks on the way in:

| Claim | Meaning | Inbound check |
|---|---|---|
| `v` | Envelope version | Must be `1`. |
| `iat` | Minted at (seconds) | A number, not more than 60 s in the future (skew). |
| `exp` | Expires at | A number, `now < exp`. |
| `m` | Method | Equals the inbound method. |
| `t` | Target | Tool or prompt name, or resource URI, of the inbound request. |
| `a` | Arguments digest | 16 bytes of SHA-256 over canonical JSON, base64url. |
| `s` | Sealed plaintext | The handler's own state, returned after verification. |
| `aud` | Audience | Equals `security.audience` or the boundary's `default_audience`. |
| `p` | Principal | Salted, truncated SHA-256 tag compared in constant time with the current token's principal. |

A rejection is always the same wire answer (`INVALID_PARAMS`, "Invalid or expired requestState", `data={"reason": "invalid_request_state"}`); only the server log names the real reason (expired, request binding, audience, principal drift, malformed, codec error). Sealing failures are `INTERNAL_ERROR` and never leak the codec's exception text.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `Extension` | `extension.py` | `identifier`, `requires_extensions`, `requires_capabilities` | Base class for opt-in bundles. |
| `ToolBinding` / `ResourceBinding` / `MethodBinding` | `extension.py` | fn + meta + kwargs / resource / method + params type + handler + versions | What an extension contributes. |
| `ResourceProvider` | `extension.py` | `list_resources`, `read_resource` | Request-dependent resources. |
| `MethodMiddleware` | `_method_middleware.py` | `_HOOKS` dispatch | Typed per-method middleware. |
| `OutgoingMiddleware` | `_middleware.py` | `_fn` | Filters what the server sends. |
| `OpenTelemetryMiddleware` | `_otel.py` | span attributes | Tracing layer. |
| `SubscriptionBus` | `subscriptions.py` | `publish`, `subscribe` | Fan-out seam. |
| `ListenHandler` | `subscriptions.py` | `bus`, `max_subscriptions`, `max_buffered_events`, `_streams` | Serves listen streams. |
| `RequestStateSecurity` | `request_state.py` | `codec`, `ttl`, `bind_principal`, `audience` | requestState policy. |
| `AESGCMRequestStateCodec` | `request_state.py` | key ring, mint kid | Built-in crypto. |
| `RequestStateBoundary` | `request_state.py` | `_security`, `_audience` | Seals and verifies. |
| `Apps` | `apps.py` | `_tools`, `_resources` | The Apps extension. |

## Pseudocode

Middleware composition inside the runner:

```python
async def composed(ctx):
    chain = inner_handler              # validates params, calls the handler, serializes
    for layer in reversed(server.middleware):
        chain = partial(layer, call_next=chain)
    return await chain(ctx)
```

`RequestStateBoundary.__call__`, simplified:

```python
if ctx.method not in INPUT_REQUIRED_METHODS:
    return await call_next(ctx)
binding = None
if (wire := ctx.params.get("requestState")) is not None:
    plaintext, binding = unseal_and_check(ctx, wire)   # reject -> -32602
    ctx = replace(ctx, params={**ctx.params, "requestState": plaintext})
result = await call_next(ctx)
if is_input_required(result) and (state := result.get("requestState")) is not None:
    result = {**result, "requestState": seal(ctx, state, binding)}
return result
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `middleware` | `MCPServer(...)`, `Server.middleware` | Context-tier layers, outermost first. |
| `extensions` | `MCPServer(...)`, `apply_extensions(...)` | Which extensions to enable. |
| `subscriptions` | `MCPServer(...)` | Bus instance, `None` for in-memory, `False` to leave `subscriptions/listen` unserved. |
| `max_subscriptions`, `max_buffered_events` | `ListenHandler(...)` | Concurrency and backlog caps (1024 each by default). |
| `request_state_security` | `MCPServer(...)` | `RequestStateSecurity` policy; default ephemeral key. |
| `keys`, `codec`, `ttl`, `bind_principal`, `audience` | `RequestStateSecurity(...)` | Codec choice, lifetime, principal binding, service identity. |
| `requires_extensions`, `requires_capabilities` | `Extension` subclass | Startup dependency checks. |
| `protocol_versions` | `MethodBinding(...)` | Restrict a custom method to some wire versions. |

## How it connects

- **To §08:** the runner composes `Server.middleware` around `_inner`, and `_serialize` runs after it; handler wrappers live below the runner's params validation.
- **To §09:** `MCPServer` installs `RequestStateBoundary` and the extension wrappers, and owns the `SubscriptionBus` and the tools that resolvers feed.
- **To §10:** listen streams ride a request's response stream (SSE mode or duplex stdio), so the transport determines whether a stream is even possible.
- **To §12:** `authenticated_principal` reuses the bearer token's `(client, issuer, subject)` identity, the same components as session ownership.
- **To §13:** the Apps extension and the Skills extension are consumers of the `Extension` API described here.

## Not confirmed

- I did not exercise an extension end to end; the registration order and lifespan nesting are read from `_extensions.py` and `_apply_extensions.py`.
- The exact OTel span recording for each result type lives in `mcp.shared._otel`, which I did not read in full.
- `requestState` rotation semantics are documented in the class docstring; I did not run a rotation scenario.
