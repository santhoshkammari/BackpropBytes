# 00. Overview: the MCP Python SDK at 159edd3

> This guide reads the Model Context Protocol Python SDK at commit 159edd3 (2026-12-20). It is a whole-repository deep dive: the protocol model, the dispatcher, the client, the server, the transports, auth, extensions and the source tree. Sections 01-14 each cover one subsystem and can be read on their own; this page is the map and the summary.

## In one picture

```mermaid
flowchart TD
    subgraph APP["Application layer"]
        A1["MCPServer: decorated functions"]
        A2["Client: high-level calls + callbacks"]
        A3["Extensions: Apps, Skills, your own"]
    end
    subgraph KERNEL["Kernel per side"]
        K1["ServerRunner: typed handler dispatch"]
        K2["ClientSession: typed server-to-client handling"]
    end
    subgraph CORE["Shared core"]
        C1["JSONRPCDispatcher: one loop, both eras"]
        C2["middleware chain"]
        C3["Method declarations"]
    end
    subgraph WIRE["Wire"]
        W1["mcp_types: models + version surfaces"]
        W2["handshake era (<= 2025-11-25)"]
        W3["modern era (2026-07-28)"]
    end
    subgraph TRANSPORT["Transports"]
        T1["stdio"]
        T2["SSE"]
        T3["Streamable HTTP"]
        T4["in-memory / direct"]
    end
    A1 --> K1
    A2 --> K2
    A3 --> A1
    K1 --> C1
    K2 --> C1
    C1 --> C2
    C1 --> W1
    W1 --> W2
    W1 --> W3
    C1 --> T1
    C1 --> T2
    C1 --> T3
    C1 --> T4
```

## What this part does

MCP is a JSON-RPC 2.0 protocol that lets an LLM application (a *host*) connect to *servers* that expose tools, resources and prompts, and lets servers call back into the client for things like sampling, elicitation and roots. The Python SDK is the reference implementation of both sides plus the transports.

This repository is the v2 generation of the SDK (`docs/index.md` says "These docs are for v2"). At this commit:

- The protocol has **two eras**. In the handshake era (`initialize` … `notifications/initialized`, up to 2025-11-25) a connection negotiates a version and then keeps a session with a back-channel. At **2026-07-28** there is no handshake: the client sends one `server/discover` probe, and each request is a self-contained exchange with no session and no server-to-client requests. The SDK serves both, and a `Client` in `auto` mode negotiates for you.
- The wire types live in a **separate `mcp-types` package** inside the same workspace, with one module per protocol revision holding that revision's exact surface.
- `FastMCP` is now **`MCPServer`**; `server/fastmcp.py` remains as a compatibility alias.
- Extensions (MCP Apps, Skills) are a first-class contribution model on both server and client.

**Why read the source instead of the docs:** the docs describe what the SDK does; the code shows how, and this guide is about how. Where the code and my expectations disagreed (version gates, stateless HTTP, the modern single-exchange path), the code won.

## File map

This guide's sections, and what each covers:

| Section | Subsystem | Main source |
|---|---|---|
| 00 | Overview and map | this file |
| 01 | Entrypoints, public API and CLI | `mcp/__init__.py`, `_method.py`, `cli/` |
| 02 | Wire types and protocol versions | `src/mcp-types/` |
| 03 | The dispatch engine | `shared/jsonrpc_dispatcher.py`, `shared/dispatcher.py` |
| 04 | Shared utilities | `shared/` (URI templates, middleware, inbound, message, subscriptions) |
| 05 | Client and ClientSession | `client/client.py`, `client/session.py` |
| 06 | Client transports | `client/stdio.py`, `sse.py`, `streamable_http.py`, `session_group.py` |
| 07 | Client OAuth | `client/auth/`, `client/oauth/` |
| 08 | The low-level server | `server/lowlevel/`, `server/runner.py`, `connection.py`, `session.py` |
| 09 | MCPServer | `server/mcpserver/` |
| 10 | Server transports | `server/stdio.py`, `sse.py`, `streamable_http.py`, `streamable_http_manager.py`, `_streamable_http_modern.py` |
| 11 | Server runtime: middleware, extensions, subscriptions, requestState | `server/_middleware.py`, `_method_middleware.py`, `_extensions.py`, `extension.py`, `subscriptions.py`, `request_state.py` |
| 12 | Server auth | `server/auth/` |
| 13 | Extensions and Skills | `extensions/skills/`, `client/extension.py` |
| 14 | Source tree | the whole repository |

At the repository level: `src/mcp` is about 47k lines in 185 Python files, `src/mcp-types` about 10k lines in 8 files, and `tests/` 341 files and 114k lines. Section 14 has the per-directory breakdown.

## How it works, step by step

### The shape of the SDK

Every MCP interaction is the same three-layer stack:

1. **A transport** turns some channel (a pipe, an HTTP request, an in-memory pair) into two streams: `read_stream` of `SessionMessage | Exception` and `write_stream` of `SessionMessage`. It knows nothing about methods.
2. **A dispatcher** reads the streams, routes requests to handlers, matches responses to pending calls, and applies middleware. It is the same loop on both sides, parameterised by the session object.
3. **A kernel** on each side turns untyped JSON into typed calls: `ServerRunner` validates params and invokes server handlers; `ClientSession` invokes callbacks and resolves pending requests.

Above that, `MCPServer` builds handlers from decorated functions, and `Client` offers one method per protocol operation. The wire types are shared by all layers, and every model is defined once per protocol revision it exists in.

### The two protocol eras

```mermaid
flowchart LR
    subgraph HS["Handshake era (<= 2025-11-25)"]
        H1["initialize (version proposed)"]
        H2["initialize result (version chosen)"]
        H3["notifications/initialized"]
        H4["session + GET stream + server-to-client requests"]
        H1 --> H2 --> H3 --> H4
    end
    subgraph MOD["Modern era (2026-07-28)"]
        M1["server/discover probe"]
        M2["DiscoverResult"]
        M3["one request per POST, _meta carries version + client info"]
        M4["subscriptions/listen for server events"]
        M5["no session, no back-channel, no initialize"]
        M1 --> M2 --> M3 --> M4
    end
```

The era changes real behaviour: which methods exist, whether a server may send a request, how logging is delivered, how change notifications travel, and how a tool asks for more input. The SDK expresses this with per-version type surfaces and per-version gates in the dispatcher and kernel rather than with two separate implementations, except where the wire shape really differs (the modern HTTP entry is its own module).

### What the SDK is opinionated about

- **Typed everywhere.** Handlers receive pydantic models, not dicts; results are validated against the negotiated version's surface before they are sent.
- **One `Method` object.** A method's name, params type and result type are declared once (`mcp/_method.py`) and reused by the client, the server and extensions.
- **Streams, not callbacks.** Transports and the dispatcher communicate through anyio streams, which is what makes in-process testing and multiple transports fall out of the same code.
- **Back-channels are explicit.** The connection object knows whether it can send a request, so a stateless or modern deployment fails with `NoBackChannelError` instead of hanging.
- **Seams over forks.** OAuth, extensions, event stores, subscription buses and request-state codecs are protocols you implement, not branches you patch.

## Key data structures

| Type | Where | Role |
|---|---|---|
| `JSONRPCMessage` (`Request`, `Notification`, `Response`, `Error`) | `mcp_types/jsonrpc.py` | The four wire envelopes. |
| `Method` | `mcp/_method.py` | One method's declaration. |
| `SessionMessage` | `shared/message.py` | A message plus metadata, as it moves through streams. |
| `JSONRPCDispatcher` | `shared/jsonrpc_dispatcher.py` | The shared read/write loop. |
| `ServerRunner` / `Connection` / `ServerSession` | `server/runner.py`, `connection.py`, `session.py` | Server kernel and its per-request state. |
| `ClientSession` / `Client` | `client/session.py`, `client/client.py` | Client kernel and ergonomic API. |
| `MCPServer` / `Context` | `server/mcpserver/` | Function-oriented server API. |
| `AccessToken` / `AuthSettings` | `server/auth/` | Authorization identity and configuration. |
| `Skill` / `SkillCatalog` | `extensions/skills/` | Skills extension data. |

## Pseudocode

A complete server and client, and what they trigger underneath:

```python
from mcp.server import MCPServer
from mcp.client import Client

server = MCPServer("Bookshop")

@server.tool()
def add(a: int, b: int) -> int:
    return a + b

# server side, underneath:
#   Tool.from_function(add) -> func_metadata -> args model + JSON schema
#   lowlevel Server(on_list_tools=..., on_call_tool=...) -> ServerRunner -> JSONRPCDispatcher

async with Client(server) as client:          # in-process transport
    result = await client.call_tool("add", {"a": 1, "b": 2})
    # client: JSONRPCDispatcher sends tools/call, matches the response id
    # server: transport pair -> dispatcher -> runner -> validate -> handler -> serialize
```

Protocol negotiation in `Client`:

```python
match mode:
    case "auto":
        try:    discover = await probe("server/discover", newest)   # modern server
        except: discover = None                                     # fall back
        if discover is None: await initialize_handshake()
    case "legacy":          await initialize_handshake()
    case version if pin:    adopt(version)                            # no traffic at all
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `mode` | `Client(...)` | `auto` (probe then fall back), `legacy` (handshake), or a modern version pin. |
| `prior_discover` | `Client(...)` | Reuse a saved `DiscoverResult` to skip negotiation on reconnect. |
| Transport | `Client(...)`, `MCPServer.run(...)` | stdio, SSE, Streamable HTTP, in-process. |
| `json_response`, `stateless_http` | HTTP apps | Response mode and session behaviour. |
| `auth`, `token_verifier`, `auth_server_provider` | HTTP apps | OAuth resource/authorization server behaviour. |
| `extensions` | `MCPServer(...)`, `Client(...)` | Opt into Apps, Skills or your own. |
| `middleware` | `MCPServer(...)`, `Server.middleware` | Wrap every inbound message. |
| `event_store`, `subscriptions` | HTTP apps, `MCPServer(...)` | Resumability and the 2026 listen stream. |

## How it connects

Read in order for a full pass: 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13 → 14. Read the overview (this page) first, and §14 whenever you need to locate a file.

If you only care about one side:

- **Server author:** 01, 02, 09, 08, 10, 11, 12.
- **Client author:** 01, 02, 05, 06, 07, 03.
- **Protocol/type work:** 02, 03, 04.
- **Extensions:** 11, 13.

## Not confirmed

- This overview is written after sections 01-14 and summarizes them; where a detail is contested, the section is authoritative.
- The "declared" protocol version names come from the code's constants at this commit; later revisions will add more.
