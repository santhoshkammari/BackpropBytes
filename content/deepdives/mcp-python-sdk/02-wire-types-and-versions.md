# 02. Wire types and protocol versions

> Scope: `src/mcp-types/mcp_types/` (`__init__.py`, `_types.py`, `jsonrpc.py`, `methods.py`, `version.py`, `_wire_base.py`, `_v2025_11_25/`, `_v2026_07_28/`) and `src/mcp/types/` (the `mcp.types` mirror). Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    SPEC["MCP schema JSON per revision (schema/2026-07-28.json, ...)"] --> GEN["scripts/gen_surface_types.py"]
    GEN --> V25["mcp_types._v2025_11_25 (exact wire shapes)"]
    GEN --> V26["mcp_types._v2026_07_28 (exact wire shapes)"]
    V25 --> MAP["mcp_types.methods surface maps: (method, version) to wire type"]
    V26 --> MAP
    MONO["mcp_types._types monolith models (one model per construct, all versions)"] --> MAP
    MAP --> PARSE["parse_* / validate_* / serialize_* functions"]
    PARSE --> APP["application code: ClientSession, Connection, MCPServer"]
    ALIAS["mcp.types (permanent alias)"] --> MONO
    ALIAS --> MAP
    VER["mcp_types.version registry"] --> MAP
```

MCP changes on a date-stamped schedule. Every revision keeps the same core, but fields are added, removed or renamed, and 2026-07-28 is a large break: no handshake, no session, no server-initiated requests. The SDK must speak the newest revision and every older one, and it must do so without making application code care which version a given connection negotiated.

The solution is three layers of types, not one: exact generated models per revision, a version-free "monolith" model set for user code, and a registry that maps `(method, version)` to the right shape.

## What this part does

**What goes in:** raw JSON from the wire (a method string, a params object), and a negotiated protocol version string.

**What comes out:**

- Validated pydantic models for every JSON-RPC envelope and every MCP request, result and notification.
- A single version-superset model per construct (`mcp_types.Tool`, `mcp_types.CallToolResult`, ...) that application code can handle without branching on version.
- Parse and serialize functions that check the version-exact shape first, then hand back the monolith model.
- The protocol-version registry that every negotiation decision reads.

**Why the split:** the exact shapes are generated from the official schema and must not drift, so they live in `_v*` packages marked internal. The monolith is hand-shaped for ergonomics and stability, so user code pins to it. The maps join the two and enforce the version gate by key absence.

## File map

| Path | One line |
|---|---|
| `mcp_types/__init__.py` | Re-exports the monolith (`_types`) and binds the `jsonrpc`, `methods`, `version` submodules. |
| `mcp_types/_types.py` | 2 209 lines of hand-written version-superset models: `MCPModel`, `Request`, `Notification`, `Result`, capabilities, `Tool`, `CallToolResult`, `InitializeRequest`, `DiscoverResult`, ... plus the reserved `_meta` keys. |
| `mcp_types/jsonrpc.py` | JSON-RPC 2.0 envelopes, `RequestId`, `ErrorData`, every error-code constant. |
| `mcp_types/methods.py` | Surface maps per direction (`CLIENT_REQUESTS`, `SERVER_REQUESTS`, ...), monolith maps, `parse_*` / `validate_*` / `serialize_*`, `CACHEABLE_METHODS`, `INPUT_REQUIRED_METHODS`. |
| `mcp_types/version.py` | The protocol-version registry and `is_version_at_least`. |
| `mcp_types/_wire_base.py` | `WireModel` (populate by name) and `enable_collection_fail_fast`. |
| `mcp_types/_v2025_11_25/__init__.py` | Generated exact wire shapes for 2025-11-25 (also used for every earlier handshake version). |
| `mcp_types/_v2026_07_28/__init__.py` | Generated exact wire shapes for 2026-07-28 (148 model classes). |
| `mcp/types/__init__.py` | `from mcp_types import *`; a permanent alias, every name the same object. |
| `mcp/types/jsonrpc.py`, `methods.py`, `version.py` | The same mirror for the three submodules. |

## How it works, step by step

### The version registry

`mcp_types/version.py` is deliberately a small enumerated set, not a date comparison. Its docstring explains why: future identifiers are not guaranteed to be date-shaped, and an unknown peer string like `"zzz"` must not accidentally compare newer than `"2025-11-25"`.

| Name | Value at this commit | Meaning |
|---|---|---|
| `KNOWN_PROTOCOL_VERSIONS` | `2024-11-05`, `2025-03-26`, `2025-06-18`, `2025-11-25`, `2026-07-28` | Every released revision, oldest to newest. |
| `HANDSHAKE_PROTOCOL_VERSIONS` | the first four | Reachable through the `initialize` handshake. |
| `MODERN_PROTOCOL_VERSIONS` | `2026-07-28` | Uses the stateless per-request envelope. |
| `SUPPORTED_PROTOCOL_VERSIONS` | the union | Deprecated: kept for v1 compatibility. |
| `LATEST_PROTOCOL_VERSION` | `2026-07-28` | Newest of any era. |
| `LATEST_HANDSHAKE_VERSION` | `2025-11-25` | Client offer and server counter-offer default. |
| `LATEST_MODERN_VERSION` | `2026-07-28` | `server/discover` probe default. |
| `OLDEST_SUPPORTED_VERSION` | `2024-11-05` | Oldest handshake revision. |

`is_version_at_least(version, minimum)` returns `False` for an unknown version (conservative), raises `ValueError` if `minimum` itself is not known, and otherwise compares indexes in `KNOWN_PROTOCOL_VERSIONS`.

The two eras behave differently at the connection level:

```mermaid
flowchart LR
    C["Client enters async with"] --> AUTO{"mode"}
    AUTO -->|auto| PROBE["send server/discover at LATEST_MODERN_VERSION"]
    PROBE -->|answers| MODERN["modern session: 2026-07-28, no session id"]
    PROBE -->|error| HANDSHAKE["initialize handshake: offer LATEST_HANDSHAKE_VERSION"]
    HANDSHAKE --> NEG["server counter-offer or accept"]
    AUTO -->|legacy| HANDSHAKE
    AUTO -->|"2026-07-28 (pin)"| MODERN
    MODERN --> NOBC["no server-initiated requests: no back-channel"]
    NEG --> BC["back-channel allowed if transport supports it"]
```

### JSON-RPC envelopes and error codes

`jsonrpc.py` holds the four envelope models (`JSONRPCRequest`, `JSONRPCNotification`, `JSONRPCResponse`, `JSONRPCError`), the `JSONRPCMessage` union and a `TypeAdapter` for parsing it. `RequestId` is `Annotated[int, Field(strict=True)] | str`: a float or a bool is not an id.

`ErrorData` is the one error envelope (`code`, `message`, `data`). The code constants are documented with the spec's allocation policy:

| Code | Name | Source |
|---|---|---|
| `-32700` | `PARSE_ERROR` | JSON-RPC |
| `-32600` | `INVALID_REQUEST` | JSON-RPC |
| `-32601` | `METHOD_NOT_FOUND` | JSON-RPC |
| `-32602` | `INVALID_PARAMS` | JSON-RPC |
| `-32603` | `INTERNAL_ERROR` | JSON-RPC |
| `-32000` | `CONNECTION_CLOSED` | SDK-only, implementation-defined band |
| `-32001` | `REQUEST_TIMEOUT` | SDK-only |
| `-32020` | `HEADER_MISMATCH` | 2026-07-28 spec |
| `-32021` | `MISSING_REQUIRED_CLIENT_CAPABILITY` | 2026-07-28 spec |
| `-32022` | `UNSUPPORTED_PROTOCOL_VERSION` | 2026-07-28 spec |
| `-32042` | `URL_ELICITATION_REQUIRED` | 2025-11-25 only |

The comment explains the band: `-32000..-32019` is implementation-defined, `-32020..-32099` is reserved for spec codes allocated from `-32020`, and `-32002` / `-32042` are retired and never reused.

### The monolith: one model per construct

`_types.py` defines `MCPModel`, whose config uses `alias_generator=to_camel` with `populate_by_name=True`. Python attributes are snake_case; the wire is camelCase. That one decision explains a whole migration note: `result.is_error` in Python, `"isError"` in JSON.

The generic bases give every message the same skeleton:

| Base | Fields |
|---|---|
| `Request[ParamsT, MethodT]` | `method`, `params`, plus `jsonrpc="2.0"` and `id` |
| `Notification[ParamsT, MethodT]` | `method`, `params` |
| `Result` | `_meta` and nothing else |
| `PaginatedRequest` | adds `cursor` to params |
| `PaginatedResult` | adds `next_cursor` |
| `CacheableResult` | adds `ttl_ms`, `cache_scope` |
| `EmptyResult` | a `Result` with no extra fields |

A concrete model then only declares its own fields, for example `CallToolRequest(Request[CallToolRequestParams, Literal["tools/call"]])`.

The module also defines the reserved `_meta` keys, which are the machine-readable part of the 2026 envelope:

| Key | Meaning |
|---|---|
| `io.modelcontextprotocol/protocolVersion` | Protocol version for this request (must match the HTTP header on HTTP). |
| `io.modelcontextprotocol/clientInfo` | Client `Implementation`. |
| `io.modelcontextprotocol/clientCapabilities` | Per-request `ClientCapabilities`. |
| `io.modelcontextprotocol/logLevel` | Desired log level (introduced and deprecated in the same revision). |
| `io.modelcontextprotocol/serverInfo` | Server `Implementation` on results. |

`DEFAULT_NEGOTIATED_VERSION = "2025-03-26"` exists because the spec says what a server must assume when a client sends no version at all.

### The generated surface packages

`_v2025_11_25` and `_v2026_07_28` are generated from the schema JSON by `scripts/gen_surface_types.py`; their module docstrings state the schema file and its SHA-256. Each class subclasses `WireModel`, which sets `populate_by_name=True`, and each class chooses `extra="ignore"`. The 2026 package has 148 classes.

These models are the *version-exact* wire shapes: the field set a given revision's schema defines, with nothing from other revisions. They are internal on purpose. The comment in `methods.py` says it plainly: the `_v*` packages are validators, not for direct import.

`_wire_base.enable_collection_fail_fast` rewrites a pydantic core schema so every list, dict, set, tuple gets `fail_fast=True`. Without it, a bad element deep in a long list would collect all errors; with it, validation stops at the first one. The monolith uses the same helper through `MCPModel`.

### The method maps and parse pipeline

`methods.py` is where the layers meet. It keeps:

- **Surface maps:** `CLIENT_REQUESTS[(method, version)] -> exact wire model`, and the same for `CLIENT_NOTIFICATIONS`, `CLIENT_RESULTS`, `SERVER_REQUESTS`, `SERVER_NOTIFICATIONS`, `SERVER_RESULTS`. A version that does not have a method simply has no key: **key absence is the version gate**.
- **Monolith maps:** `MONOLITH_REQUESTS[method] -> version-free model`, and the same for the other directions.
- **Parse functions:** `parse_client_request`, `parse_server_request`, `parse_client_result`, `parse_server_result`, and notification versions.
- **Validate and serialize functions:** the same checks without the monolith conversion, plus `serialize_server_result`.
- **Derived sets:** `CACHEABLE_METHODS` and `INPUT_REQUIRED_METHODS`, computed from `MONOLITH_RESULTS` by checking for `CacheableResult` / `InputRequiredResult` arms.

The parse path for a server request is two validations:

```python
def parse_server_request(method, version, params):
    check_known_version(version)              # else ValueError
    wire = SERVER_REQUESTS[(method, version)]  # else KeyError: version gate
    wire.model_validate({**REQUEST_STUB, **body(method, params)}, by_name=False)
    return MONOLITH_REQUESTS[method].model_validate(body(method, params), by_name=False)
```

The first validation checks the exact revision shape. The second builds the model user code wants. `by_name=False` means the wire aliases (camelCase) are what is matched, not the Python names.

Why two validations? The exact model can reject a field the monolith would silently accept, and the monolith can carry fields from other revisions that this version must not see. Doing both keeps the version gate honest and the user API stable.

### The `mcp.types` alias

`mcp/types/__init__.py` is a wildcard mirror: `from mcp_types import *`, with `__all__` copied. The three submodules mirror the same way. The docstring states the contract: every name is the same object, so `mcp.types.Tool is mcp_types.Tool`. That is why a v1 codebase can keep writing `import mcp.types as types` after the wire types moved to their own distribution.

The reason for the split is dependency weight: `mcp-types` needs only pydantic and typing-extensions, so a gateway, proxy or code generator can use MCP's wire shapes without installing an HTTP stack. `mcp` depends on `mcp-types` at an exact version and re-exposes it.

## Key data structures

| Type | Module | Fields | Role |
|---|---|---|---|
| `RequestId` | `jsonrpc.py` | strict `int` or `str` | Correlates requests and responses. |
| `JSONRPCRequest` | `jsonrpc.py` | `jsonrpc`, `id`, `method`, `params` | Request envelope. |
| `JSONRPCNotification` | `jsonrpc.py` | `jsonrpc`, `method`, `params` | Notification envelope. |
| `JSONRPCResponse` | `jsonrpc.py` | `jsonrpc`, `id`, `result` | Success envelope. |
| `JSONRPCError` | `jsonrpc.py` | `jsonrpc`, `id` (nullable), `error` | Error envelope. |
| `ErrorData` | `jsonrpc.py` | `code`, `message`, `data` | The error payload. |
| `MCPModel` | `_types.py` | camelCase aliases, populate by name | Base of every monolith model. |
| `Request[ParamsT, MethodT]` | `_types.py` | `method`, `params`, `id` | Generic request. |
| `Result` | `_types.py` | `_meta` | Generic result. |
| `CacheableResult` | `_types.py` | `ttl_ms`, `cache_scope` | Result with cache hints. |
| `InitializeRequestParams` | `_types.py` | `protocol_version`, `capabilities`, `client_info` | Handshake offer. |
| `DiscoverResult` | `_types.py` | `supported_versions`, `capabilities`, `instructions`, ... | Modern probe answer. |
| `Tool` | `_types.py` | `name`, `title`, `description`, `input_schema`, `output_schema`, `annotations`, ... | Tool description. |
| `CallToolResult` | `_types.py` | `content`, `structured_content`, `is_error`, ... | Tool answer. |

## Pseudocode

`is_version_at_least`, from `version.py`:

```python
KNOWN = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28")

def is_version_at_least(version, minimum):
    if minimum not in KNOWN:
        raise ValueError("minimum must be a known protocol version")
    if version not in KNOWN:
        return False          # unknown peer: never assume it is new
    return KNOWN.index(version) >= KNOWN.index(minimum)
```

The version-gated parse, simplified from `methods.py`:

```python
def parse_server_request(method, version, params):
    if version not in KNOWN_PROTOCOL_VERSIONS:
        raise ValueError(version)
    try:
        wire_type = SERVER_REQUESTS[(method, version)]   # version gate
    except KeyError:
        raise KeyError(f"{method} does not exist at {version}")
    body = {"method": method, "jsonrpc": "2.0", "id": 0, "params": params}
    wire_type.model_validate(body, by_name=False)        # exact revision shape
    return MONOLITH_REQUESTS[method].model_validate(body, by_name=False)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `surface=` | `parse_server_request(...)` and friends | Admit custom methods by passing an extended `(method, version) -> model` map. |
| `monolith=` | same | Choose which version-free model the result is parsed into. |
| `extra` | each `WireModel` subclass | Whether unknown wire fields are ignored or rejected; generated classes set it per schema. |
| `DEFAULT_NEGOTIATED_VERSION` | `_types.py` | `2025-03-26`, the assumed version when a client sends none. |

## How it connects

- **To §03:** JSON-RPC envelopes from this package are what the dispatch engine carries in `SessionMessage`; `ErrorData` is the error type it writes.
- **To §05 / §08:** sessions validate inbound params and serialize results through `methods.py`, and read the version registry to decide handshake versus modern behavior.
- **To §09:** `MCPServer` exposes these monolith models in its decorator signatures and tool results.
- **To §10:** transports read `PROTOCOL_VERSION_HEADER` and the registry to classify an inbound request.
- **To §07 / §12:** the OAuth models live in `mcp/shared/auth.py`, not here; this package has no HTTP or auth dependency by design.

## Not confirmed

- I did not run `scripts/gen_surface_types.py` or compare the generated classes against the schema JSON field by field. The mapping from schema to class is asserted by the generator header and the SHA-256 it records.
- The docstring says `mcp.types` names are "the same object" as `mcp_types` names. I read the wildcard imports that make this true, but did not run an identity check for every exported name.
