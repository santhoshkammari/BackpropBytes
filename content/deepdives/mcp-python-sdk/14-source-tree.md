# 14. Source tree: where everything lives

> Scope: the whole repository at commit 159edd3, measured with `find … -name '*.py' | xargs wc -l`. Source: modelcontextprotocol/python-sdk.

## In one picture

```mermaid
flowchart TD
    ROOT["python-sdk"] --> SRC["src/"]
    ROOT --> DOCS["docs/, docs_src/, i18n/"]
    ROOT --> EXAMPLES["examples/"]
    ROOT --> TESTS["tests/"]
    ROOT --> META["pyproject.toml, AGENTS.md, VERSIONING.md, schema/"]
    SRC --> MCPP["mcp/ (the SDK)"]
    SRC --> TYPES["mcp-types/ (wire types package)"]
    MCPP --> EVERY["__init__ + _method: Method, MCPServer, Client"]
    MCPP --> CLIENT["client/"]
    MCPP --> SERVER["server/"]
    MCPP --> SHARED["shared/"]
    MCPP --> CLI["cli/"]
    MCPP --> EXT["extensions/skills/"]
    MCPP --> OS["os/"]
    MCPP --> WIRE["types/ (re-export shims)"]
    CLIENT --> CAUTH["auth/, oauth/"]
    SERVER --> LOW["lowlevel/, mcpserver/, auth/, handlers…"]
    TYPES --> VERSIONS["_v2025_11_25/, _v2026_07_28/"]
```

The package is a two-project workspace: the `mcp` package you import, and the standalone `mcp-types` package that holds the wire models and the per-version protocol surfaces. Everything else is documentation, examples and tests.

## What this part does

**What goes in:** a checkout of the repository.

**What comes out:** a map you can use to find the code behind each section of this guide, plus the sizes that tell you where the mass is: roughly 47k lines in `src/mcp`, 10k in `src/mcp-types`, and 114k in 341 test files.

**Why it matters:** this SDK is large for a protocol implementation, and the layout is deliberate: a small core (`__init__`, `_method`), a client tree, a server tree, shared plumbing, and wire types in their own distribution. Knowing which tree a concern lives in is most of the work of reading it.

## File map

Top level:

| Path | What it holds |
|---|---|
| `src/mcp/` | The SDK package (below). |
| `src/mcp-types/` | `mcp_types`: wire models, method registry, version constants, per-version surfaces. |
| `docs/`, `docs_src/`, `i18n/` | Prose, runnable snippets, translations. |
| `examples/` | Servers, clients, auth setups, stories (including skills). |
| `tests/` | 341 files: unit, integration, conformance, extensions. |
| `schema/` | The protocol's JSON schema. |
| `pyproject.toml` | Packaging: Python ≥ 3.11, extras `rich`, `cli`, `skills`; console script `mcp`. |
| `AGENTS.md`, `VERSIONING.md`, `RELEASE.md`, `ROADMAP.md`, `SECURITY.md` | Working rules and process docs. |

`src/mcp`, by directory:

| Directory | Files | Lines | What it is |
|---|---:|---:|---|
| `mcp/` (top) | 2 | 248 | `__init__.py` (public exports, `Method`) and `_method.py`. |
| `mcp/cli/` | 3 | 653 | `mcp` console script: `run`, `dev`, `install`, `version`. |
| `mcp/client/` | 18 | 6300 | Client, ClientSession, transports, session groups. |
| `mcp/client/auth/` | 5 | 1498 | OAuth client provider, auth extension plumbing. |
| `mcp/client/auth/extensions/` | 3 | 670 | Client-side auth extensions. |
| `mcp/client/oauth/` | 33 | 4401 | OAuth flows, token storage, PKCE, discovery. |
| `mcp/server/` | 29 | 7564 | Server, runner, connection, transports, extensions runtime. |
| `mcp/server/lowlevel/` | 3 | 957 | `Server` and helper types. |
| `mcp/server/mcpserver/` | 6 | 3008 | `MCPServer`, `Context`, resolvers, resource helpers. |
| `mcp/server/mcpserver/tools/` | 3 | 356 | Tool and ToolManager. |
| `mcp/server/mcpserver/resources/` | 5 | 730 | Resource, template, manager. |
| `mcp/server/mcpserver/prompts/` | 4 | 304 | Prompt and manager. |
| `mcp/server/mcpserver/utilities/` | 6 | 968 | Function metadata, context injection, logging. |
| `mcp/server/auth/` | 7 | 777 | Provider protocol, routes, settings. |
| `mcp/server/auth/handlers/` | 6 | 786 | authorize, token, register, revoke, metadata. |
| `mcp/server/auth/middleware/` | 4 | 360 | Bearer auth, client auth, auth context. |
| `mcp/shared/` | 31 | 5704 | Dispatcher, middleware, inbound classification, URI templates, message types, subscriptions. |
| `mcp/extensions/skills/` | 7 | 1304 | The Skills extension (SEP-2640). |
| `mcp/os/` + `posix/` + `win32/` | 5 | 425 | Platform file-descriptor helpers. |
| `mcp/types/` | 4 | 70 | Re-export shims from `mcp_types` (`__init__`, `jsonrpc`, `methods`, `version`). |

`src/mcp-types`, by directory:

| Path | Lines | What it holds |
|---|---:|---|
| `mcp_types/__init__.py` | 453 | Public exports of every wire model and constant. |
| `mcp_types/_types.py` | 2209 | The version-neutral models (JSON-RPC, results, content, capabilities). |
| `mcp_types/jsonrpc.py` | 148 | JSON-RPC envelope types and the message adapter. |
| `mcp_types/methods.py` | 746 | The method registry: names, params/result types, version surfaces. |
| `mcp_types/version.py` | 74 | Version constants and comparison helpers. |
| `mcp_types/_wire_base.py` | 65 | Base model config and fail-fast collection validation. |
| `mcp_types/_v2025_11_25/__init__.py` | 3093 | The handshake-era protocol surface. |
| `mcp_types/_v2026_07_28/__init__.py` | 3321 | The modern single-exchange protocol surface. |

## How it works, step by step

### Where the mass is

```mermaid
flowchart LR
    TOTAL["Python in the repo at 159edd3"] --> SDK["src/mcp: 47,193 lines / 185 files"]
    TOTAL --> TYPES["src/mcp-types: 10,109 lines / 8 files"]
    TOTAL --> TESTS["tests: 114,301 lines / 341 files"]
    SDK --> S1["client/: 6,300"]
    SDK --> S2["server/: 7,564"]
    SDK --> S3["shared/: 5,704"]
    SDK --> S4["extensions/skills/: 1,304"]
    SDK --> S5["cli/: 653"]
```

The largest files are exactly the ones a reader of this guide will want:

| File | Lines | Section here |
|---|---:|---|
| `mcp-types/.../_v2026_07_28/__init__.py` | 3321 | §02 |
| `mcp-types/.../_v2025_11_25/__init__.py` | 3093 | §02 |
| `mcp-types/_types.py` | 2209 | §02 |
| `client/session.py` | 1642 | §05 |
| `server/mcpserver/server.py` | 1490 | §09 |
| `server/streamable_http.py` | 1160 | §10 |
| `client/client.py` | 1154 | §05 |
| `shared/uri_template.py` | 1134 | §04 |
| `client/auth/oauth2.py` | 967 | §07 |
| `server/lowlevel/server.py` | 943 | §08 |
| `client/streamable_http.py` | 926 | §06 |
| `server/runner.py` | 891 | §08 |
| `shared/jsonrpc_dispatcher.py` | 880 | §03 |
| `server/mcpserver/resolve.py` | 846 | §09 |
| `mcpserver/utilities/func_metadata.py` | 714 | §09 |
| `server/_streamable_http_modern.py` | 622 | §10 |

### The full tree, annotated

Files are listed at their path, with their line count where it matters. `→ §NN` points to the section of this guide that explains the file.

```text
src/
├── mcp/
│   ├── __init__.py                  public exports: MCPServer, Client, Context, Method     → §01
│   ├── _method.py                   Method: name + params type + result type              → §01
│   ├── cli/
│   │   ├── cli.py                   mcp run / dev / install / version                    → §01
│   │   └── claude.py                Claude Desktop config writer                         → §01
│   ├── client/
│   │   ├── client.py                high-level Client                                     → §05
│   │   ├── session.py               ClientSession: pending calls, callbacks, discovery    → §05
│   │   ├── stdio.py                 stdio client transport                               → §06
│   │   ├── sse.py                   legacy SSE client transport                          → §06
│   │   ├── streamable_http.py       Streamable HTTP client transport                      → §06
│   │   ├── session_group.py         many servers in one object                            → §06
│   │   ├── subscriptions.py         client-side listen demultiplexer                      → §06
│   │   ├── extension.py             ClientExtension base                                  → §13
│   │   ├── caching.py, context.py, _memory.py, _middleware.py, _probe.py,
│   │   │   _input_required.py, _message_kind.py, _transport.py, __main__.py
│   │   ├── auth/                    deprecated OAuthClientProvider + auth extensions      → §07
│   │   └── oauth/                   OAuth 2.1 client: app, steps, stores, token manager   → §07
│   ├── server/
│   │   ├── lowlevel/server.py       Server: handler registry, capabilities, ASGI apps     → §08
│   │   ├── runner.py               ServerRunner and the drivers                          → §08
│   │   ├── connection.py           Connection: per-client state, outbound channel         → §08
│   │   ├── session.py              ServerSession: server-to-client calls                  → §08
│   │   ├── context.py              ServerRequestContext, Context                         → §08
│   │   ├── stdio.py                stdio server transport                                → §10
│   │   ├── sse.py                  legacy SSE server transport                           → §10
│   │   ├── streamable_http.py       StreamableHTTPServerTransport, EventStore             → §10
│   │   ├── streamable_http_manager.py  session table, admission, era routing              → §10
│   │   ├── _streamable_http_modern.py  2026-07-28 single-exchange HTTP                    → §10
│   │   ├── transport_security.py    Host/Origin validation, request body limit            → §10
│   │   ├── subscriptions.py        subscriptions/listen, SubscriptionBus                  → §11
│   │   ├── request_state.py        sealing and verifying requestState                     → §11
│   │   ├── extension.py            Extension base and binding types                      → §11
│   │   ├── _extensions.py          extensions -> handlers, middleware, lifespans          → §11
│   │   ├── _apply_extensions.py    the same for a low-level Server                         → §11
│   │   ├── _lifespan.py            combined application + extension state                 → §11
│   │   ├── _middleware.py, _method_middleware.py, _otel.py   middleware tiers              → §11
│   │   ├── apps.py                 MCP Apps extension (io.modelcontextprotocol/ui)        → §11
│   │   ├── auth/                   provider protocol, routes, handlers, bearer middleware → §12
│   │   ├── mcpserver/              MCPServer, Context, tools, resources, prompts, resolve → §09
│   │   ├── _malformed.py, _results.py, validation.py, caching.py, models.py              → §08
│   │   └── fastmcp.py, __main__.py, __init__.py
│   ├── shared/
│   │   ├── jsonrpc_dispatcher.py    the dispatcher over stream pairs                      → §03
│   │   ├── dispatcher.py           Outbound, DispatchContext, Dispatcher, CallOptions     → §03
│   │   ├── direct_dispatcher.py    in-process dispatcher pair                             → §03
│   │   ├── message.py              SessionMessage and transport metadata                  → §03
│   │   ├── inbound.py              modern classification ladder, Mcp-Param header codec    → §03
│   │   ├── peer.py, context.py     typed peer sugar, BaseContext                          → §03
│   │   ├── _request_clock.py       pausable request timeout                               → §03
│   │   ├── _middleware.py          send middleware                                        → §04
│   │   ├── uri_template.py         RFC 6570 URI templates                                 → §04
│   │   ├── path_security.py        path traversal checks                                  → §04
│   │   ├── subscriptions.py        event vocabulary shared with Skills                     → §04
│   │   ├── exceptions.py, _otel.py, _compat.py, _per_request_error.py, _error_metadata.py,
│   │   │   transport_context.py, _stream_protocols.py, _context_streams.py, memory.py,
│   │   │   metadata_utils.py, tool_name_validation.py, auth.py, auth_utils.py, ...
│   ├── extensions/skills/          Skills server, client, catalog, verification           → §13
│   ├── os/posix, os/win32           file descriptor and console helpers                    → §10
│   └── types/                      re-export shims to mcp_types                          → §02
└── mcp-types/mcp_types/
    ├── __init__.py                 every wire model exported                             → §02
    ├── _types.py                   version-neutral models (2209 lines)                    → §02
    ├── jsonrpc.py                  envelopes and the message adapter                      → §02
    ├── methods.py                  the method registry (746 lines)                        → §02
    ├── version.py                  version constants and comparisons                      → §02
    ├── _wire_base.py               model config and collection validation                 → §02
    ├── _v2025_11_25/__init__.py     handshake-era surface (3093 lines)                     → §02
    └── _v2026_07_28/__init__.py     modern-era surface (3321 lines)                        → §02
```

### A reading order for the source

1. **Start at the entrypoint exports.** `src/mcp/__init__.py` names the public API (`MCPServer`, `Client`, `Context`, `Method`, ...). `_method.py` is the small declaration object that lets a method be described once and used by both client and server.
2. **Then the types.** Read `mcp_types/version.py`, `jsonrpc.py`, `_wire_base.py`, and the neutral models in `_types.py`; then skim one `_v20xx` file by searching for a method you care about.
3. **Then the shared core.** `jsonrpc_dispatcher.py`, `dispatcher.py`, `_middleware.py`, `inbound.py`, `message.py`.
4. **Then one side.** For the server: `lowlevel/server.py` → `runner.py` → `connection.py`/`session.py` → `mcpserver/`. For the client: `session.py` → `client.py` → transports → `auth/`.
5. **Then the transports and auth**, which are the outermost and most environment-specific layers.

### Two trees, one import

`mcp/types/*.py` are four tiny re-export modules so that code inside the SDK can import `mcp.types` and get `mcp_types` objects. The wire models themselves live in the separate `mcp-types` project, which is why the version surfaces can be generated per protocol revision without touching the SDK tree.

## Key data structures

| Structure | Where | Why it matters |
|---|---|---|
| `Method` | `mcp/_method.py` | One declaration of a method's name, params and result type, reused by client, server and extensions. |
| `mcp_types` version surfaces | `mcp_types/_v20xx/` | The per-revision shapes the SDK admits or emits. |
| `JSONRPCDispatcher` | `shared/jsonrpc_dispatcher.py` | The loop that both sides run. |
| `ServerRunner` / `ClientSession` | `server/runner.py`, `client/session.py` | The typed kernels on each side. |
| `MCPServer` | `server/mcpserver/server.py` | The function-oriented server API. |

## Pseudocode

Reproducing the measurements:

```bash
find src/mcp -name '*.py' | xargs wc -l | tail -1        # 47193
find src/mcp-types -name '*.py' | xargs wc -l | tail -1   # 10109
find tests -name '*.py' | wc -l                          # 341
find tests -name '*.py' | xargs cat | wc -l              # 114301
for d in $(find src/mcp -type d | sort); do
  n=$(find "$d" -maxdepth 1 -name '*.py' | wc -l)
  [ "$n" -gt 0 ] && printf '%-45s %2d %6d\n' "$d" "$n" "$(find "$d" -maxdepth 1 -name '*.py' -exec cat {} + | wc -l)"
done
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `requires-python` | `pyproject.toml` | Python ≥ 3.11. |
| `rich` extra | `pyproject.toml` | Rich console output for the CLI. |
| `cli` extra | `pyproject.toml` | `typer`, `python-dotenv` for the `mcp` command. |
| `skills` extra | `pyproject.toml` | `pyyaml` for the Skills extension. |
| `mcp` console script | `pyproject.toml` | `mcp = "mcp.cli:app [cli]"`. |

## How it connects

- **§01** maps to `mcp/__init__.py`, `_method.py`, `cli/`.
- **§02** maps to `src/mcp-types` and `mcp/types/`.
- **§03** maps to `shared/jsonrpc_dispatcher.py`, `shared/dispatcher.py`.
- **§04** maps to the rest of `shared/` and `os/`.
- **§05, §06, §07** map to `client/`.
- **§08, §09, §10, §11, §12** map to `server/`.
- **§13** maps to `extensions/skills/` and `client/extension.py`.

## Not confirmed

- Line counts are from this checkout at commit 159edd3 and will drift on later commits.
- `docs_src/` and `examples/` are described by role; I did not inventory every example.
- The test tree is counted, not classified: I did not map each test file to a subsystem.
