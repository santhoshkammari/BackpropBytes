# 09. MCPServer: the high-level server over functions

> Scope: `src/mcp/server/mcpserver/` (`server.py`, `context.py`, `resolve.py`, `_resources.py`, `tools/`, `resources/`, `prompts/`, `utilities/`, `exceptions.py`), `src/mcp/server/fastmcp.py`, `_apply_extensions.py`, `_lifespan.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph AUTHOR["What you write"]
        FN["plain Python functions"]
        DEC["@server.tool() / @server.resource(uri) / @server.prompt()"]
    end
    subgraph MCPS["MCPServer"]
        TM["ToolManager"]
        RM["ResourceManager"]
        PM["PromptManager"]
        CTX["Context (injected by type)"]
        SUB["SubscriptionBus"]
        EXT["extensions + interceptors"]
    end
    subgraph LOW["Low-level Server (section 08)"]
        H1["on_list_tools / on_call_tool"]
        H2["on_list_resources / on_read_resource"]
        H3["on_list_prompts / on_get_prompt"]
        H4["on_subscriptions_listen"]
    end
    DEC --> TM
    DEC --> RM
    DEC --> PM
    TM --> H1
    RM --> H2
    PM --> H3
    SUB --> H4
    EXT --> H1
    FN --> CTX
    H1 --> CTX
```

`MCPServer` is a thin policy layer over the low-level `Server`. Every decorator registers a function in a manager (tools, resources, prompts); the managers are exposed through the `on_*` handlers that the low-level server already knows how to dispatch. Nothing in this layer touches JSON-RPC.

At this commit `FastMCP` was renamed `MCPServer`; `server/fastmcp.py` remains as a 16-line compatibility module.

## What this part does

**What goes in:** decorated functions, with type hints.
- A tool: `@server.tool()` on `def add(a: int, b: int) -> int`.
- A resource: `@server.resource("resource://{city}/weather")`.
- A prompt: `@server.prompt()`.

**What comes out:**
- `tools/list` and `tools/call` backed by validated function signatures, generated JSON Schema, and structured output.
- `resources/list`, `resources/templates/list` and `resources/read` backed by URI templates with path-safety checks.
- `prompts/list` and `prompts/get`.
- `subscriptions/listen` fed by a `SubscriptionBus`.
- A `Context` object injected into any function that asks for one by type annotation.

**Why it exists:** the low-level server makes you write the schema, validate arguments, and build result objects yourself. Most servers are just functions, so this layer derives all of that from Python type hints, and keeps the low-level server for people who need full control.

## File map

| Path | One line |
|---|---|
| `mcpserver/server.py` | `MCPServer` and `Settings`: constructor, decorators, handlers, `run`, `sse_app`, `streamable_http_app`. |
| `mcpserver/context.py` | `Context`: the injected object; logging, progress, resource access, elicitation, `input_responses`/`request_state`. |
| `mcpserver/tools/base.py` | `Tool`: registration info, `from_function`, `run` (validation, resolvers, error classification). |
| `mcpserver/tools/tool_manager.py` | `ToolManager`: name-keyed registry, call routing. |
| `mcpserver/resources/base.py`, `types.py` | `Resource`, `FunctionResource`. |
| `mcpserver/resources/templates.py` | `ResourceTemplate`: URI template matching, parameter extraction, path security. |
| `mcpserver/resources/resource_manager.py` | `ResourceManager`: static resources and templates. |
| `mcpserver/prompts/base.py`, `manager.py` | `Prompt` and its registry/rendering. |
| `mcpserver/resolve.py` | Resolver dependency injection: `Resolve`, `Elicit`, `Sample`, `ListRoots`, the DAG and `input_required` batching. |
| `mcpserver/utilities/func_metadata.py` | `func_metadata`: signature → pydantic args model, JSON Schema, result conversion. |
| `mcpserver/utilities/context_injection.py` | Finds and injects the `Context` parameter. |
| `mcpserver/_resources.py` | Shared listing/reading helpers, `ProvidedResources` wrapper for extension resource providers. |
| `mcpserver/exceptions.py` | `ToolError`, `UnexpectedToolError`, `ResourceError`, `UnexpectedResourceError`, `InvalidSignature`. |
| `server/fastmcp.py` | Deprecated `FastMCP` alias of `MCPServer`. |

## How it works, step by step

### Construction: one object, three managers, one low-level server

`MCPServer(name, ..., tools=..., resources=..., extensions=..., auth=..., resource_security=..., request_state_security=..., cache_hints=..., subscriptions=..., middleware=...)` builds:

- `Settings`: a pydantic model of the debug/logging/duplicate-warning/lifespan/auth options.
- `ToolManager`, `ResourceManager`, `PromptManager`.
- A `SubscriptionBus`: `InMemorySubscriptionBus` by default, an external bus for multi-replica fan-out, or `False` to leave `subscriptions/listen` unserved.
- The low-level `Server`, with handlers wired to the managers (`on_list_tools=self._handle_list_tools`, `on_subscriptions_listen=ListenHandler(bus)`), `get_tool_input_schema=self._tool_input_schema` (so `Mcp-Param-*` headers validate without a `tools/list`), and a lifespan wrapper around the user's lifespan.
- Middleware, in a fixed order: the low-level server's defaults (OpenTelemetry) come first, then `RequestStateBoundary` (sealing `requestState`), then user middleware.

`request_state_security` is a good example of a small but real decision. Multi-round-trip requests echo an opaque `requestState` back to the server; if it is not sealed, a client could forge it. By default each `MCPServer` makes its own ephemeral key. If you share keys across workers you must also have an audience, because the seal carries the server name as its audience claim; an unnamed server would stamp a placeholder shared by every unnamed service, so the constructor raises `_MISSING_AUDIENCE` unless you name the server or set `RequestStateSecurity(audience=...)`.

### The tool pipeline

`@server.tool()` calls `ToolManager.add_tool` → `Tool.from_function`:

1. Name defaults to `fn.__name__`; lambdas require an explicit name; the name is checked against the spec's naming rules (with a warning when it is marginal).
2. The description is the explicit argument or the docstring.
3. `find_context_parameter(fn)` locates a parameter annotated `Context`.
4. `find_resolved_parameters(fn)` collects `Annotated[T, Resolve(...)]` parameters. A function that both has resolvers and returns `InputRequiredResult` is rejected: there is one input-required channel per call.
5. `func_metadata(fn, skip_names=[ctx, *resolvers])` builds a pydantic model of the arguments, the JSON input schema (`UntitledJsonSchema` keeps generated schemas free of meaningless titles), and the output conversion.
6. Invalid `x-mcp-header` annotations are rejected at registration.

`Tool.run(arguments, context, convert_result)`:

```python
try:
    validated = self.fn_metadata.validate_arguments(arguments)   # caller error -> ToolError
except ValidationError as exc:
    raise ToolError(f"Error executing tool {name}: {exc}") from exc
try:
    extra = {context_kwarg: context} if context_kwarg else {}
    if resolved_params:
        resolved = await resolve_arguments(...)                  # may need client input
        if isinstance(resolved, InputRequiredResult):
            return convert(resolved) if convert_result else resolved
        extra |= resolved
    result = await self.fn_metadata.call_fn(self.fn, is_async, keywords, extra)
    return self.fn_metadata.convert_result(result) if convert_result else result
except MCPError:
    raise                                                        # protocol error, not a tool error
except (UnexpectedToolError, UnexpectedResourceError) as exc:
    raise UnexpectedToolError(f"Error executing tool {name}: {exc}") from exc
except (ToolError, ResourceError) as exc:
    raise ToolError(f"Error executing tool {name}: {exc}") from exc
except Exception:
    raise UnexpectedToolError(f"Error executing tool {name}")     # crash text stays on the server
```

The distinction between the two error types is the server's logging and disclosure policy: an anticipated failure keeps its text and becomes `CallToolResult(is_error=True)`; a crash gets a generic message, and its traceback is logged.

`_handle_call_tool` builds a `Context(request_context=ctx, mcp_server=self, input_params=params, subscriptions=bus)` and calls the manager. `MCPError` propagates as a JSON-RPC error; anything else becomes an `is_error` tool result. Tool rejections are logged with field names only, because the rejected values are the caller's data.

The `tools/call` handler is wrapped once at construction: extension `intercept_tool_call` methods compose around it (only when at least one overrides the default), and `_call_and_wrap_for_legacy` sits outside them.

```mermaid
sequenceDiagram
    participant W as Wire
    participant R as ServerRunner
    participant M as MCPServer handler
    participant TM as ToolManager
    participant T as Tool
    participant F as FuncMetadata
    W->>R: tools/call params
    R->>M: _handle_call_tool(ctx, params)
    M->>M: build Context
    M->>TM: call_tool(name, arguments, context)
    TM->>T: run(arguments, context)
    T->>F: validate_arguments
    T->>T: resolve Resolve(...) parameters
    T->>F: call_fn(fn)
    F-->>T: Python result
    T->>F: convert_result
    F-->>T: content + structuredContent
    T-->>TM: result or ToolError
    TM-->>M: result
    M-->>R: result
    R-->>W: serialized result
```

### Resolvers

`Resolve(fn)` is dependency injection for tools. `resolve.py` builds a DAG of resolver parameters, runs each resolver with the validated arguments and the `Context`, and lets a resolver ask the client for something: `Elicit[T]` (a form or URL elicitation), `Sample` (the client's LLM), `ListRoots` (the client's filesystem roots).

The transport follows the negotiated protocol. At 2026-07-28 or later, questions are batched into one `InputRequiredResult` and the call resumes when the client retries with `input_responses` and the echoed `request_state`. Before that, each question is sent as a standalone server-to-client request in the middle of the call. Only asked outcomes ride `request_state`, so a question is asked once even though resolver bodies may re-run on every round.

### Resources and templates

`@server.resource(uri, ...)` parses the URI with `UriTemplate` at decoration time. Variables present means a template; no variables means a static resource.

- Template: the URI's variable names must equal the function's parameters (minus the context parameter). Query variables (`{?...}`, `{&...}`) are optional on the wire, so their parameters must have Python defaults.
- Static: the function may not declare extra parameters, and may not take a `Context` (context injection is only supported for templates).
- Template parameters are checked for path traversal and absolute paths by `ResourceSecurity` (default `DEFAULT_RESOURCE_SECURITY`) before the function runs.

`read_resource(uri, context)` tries extension `ResourceProvider`s first, then its own manager, and converts exceptions into `ResourceError` / `UnexpectedResourceError` with a per-URI message. `_read_from_providers` skips the providers when the incoming request already reached the application (`ctx.method == "resources/read"` and the same URI): they have already declined it, so re-reading would double-invoke them. A template function may return `InputRequiredResult`, which passes through unchanged.

### Prompts and completion

`@server.prompt()` builds a `Prompt` from the function; `prompts/get` renders it and converts the result to JSON-able messages. `@server.completion()` registers a `completion/complete` handler that truncates to the spec's 100 values per response, setting `has_more=True` (and preserving a meaningful `total`).

### Structured output across versions

Before 2026-07-28, a tool's structured output must be a JSON object, but a `RootModel` return type can be any JSON value. `MCPServer` therefore wraps both the advertised schema and the returned structured content in `{"result": ...}` for handshake-era clients (`_needs_result_wrapper`, `_wrap_output_schema`), and leaves them alone at 2026. The wrapper is applied around the handler, outside extension interceptors, so interceptors always see unwrapped results.

### Running and serving

`run(transport=...)` is synchronous and dispatches: `stdio` → `anyio.run(run_stdio_async)`, `sse` and `streamable-http` → `anyio.run(...)` around uvicorn.

- `run_stdio_async` enters `stdio_server()` and drives the low-level `Server.run`.
- `sse_app` builds `SseServerTransport`, the SSE GET route, the message POST mount, optional auth middleware (`BearerAuthBackend` + `AuthContextMiddleware`), optional OAuth authorization-server routes, protected-resource metadata routes, and custom Starlette routes last (lowest precedence).
- `streamable_http_app` delegates to the low-level server's app with the same auth inputs.
- Both auto-enable DNS-rebinding protection when bound to localhost: allowed hosts and origins are `127.0.0.1:*`, `localhost:*`, `[::1]:*` unless you pass `transport_security`.

`require_client_extension(ctx, identifier)` is the extension helper: if the client did not advertise the extension, it raises the SEP-2133 error `-32021` (`MISSING_REQUIRED_CLIENT_CAPABILITY`) with a `requiredCapabilities` payload.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `MCPServer` | `mcpserver/server.py` | `settings`, `_tool_manager`, `_resource_manager`, `_prompt_manager`, `_subscriptions`, `_lowlevel_server`, `_extensions` | The high-level server. |
| `Settings` | `mcpserver/server.py` | `debug`, `log_level`, duplicate warnings, `lifespan`, `auth` | Constructor options. |
| `Tool` | `mcpserver/tools/base.py` | `fn`, `name`, `description`, `parameters`, `fn_metadata`, `context_kwarg`, `resolved_params`, `resolver_plans`, `annotations`, `meta` | One registered tool. |
| `FuncMetadata` | `utilities/func_metadata.py` | args model, output schema, converter | Signature-derived metadata. |
| `Resource` / `FunctionResource` | `resources/types.py` | uri, name, description, mime type | A static resource. |
| `ResourceTemplate` | `resources/templates.py` | `uri_template`, `fn`, security | A parameterized resource. |
| `Prompt` | `prompts/base.py` | name, description, arguments, render | A prompt. |
| `Context` | `mcpserver/context.py` | request context, server, input params, subscriptions | The injected object. |
| `ResourceSecurity` | `resources/types.py` | path-traversal policy | Default checks on template parameters. |
| `RequestStateSecurity` | `server/request_state.py` | key material, audience | Seals multi-round-trip state. |

## Pseudocode

`MCPServer.__init__`, simplified:

```python
self.settings = Settings(...)
self._tool_manager = ToolManager(tools, warn_on_duplicate_tools)
self._resource_manager = ResourceManager(resources, ...)
self._prompt_manager = PromptManager(...)
self._subscriptions = InMemorySubscriptionBus() if subscriptions in (None, False) else subscriptions
self._lowlevel_server = Server(
    name=name or "mcp-server",
    on_list_tools=self._handle_list_tools,
    on_list_resources=self._handle_list_resources,
    on_read_resource=self._handle_read_resource,
    on_list_prompts=self._handle_list_prompts,
    on_get_prompt=self._handle_get_prompt,
    on_subscriptions_listen=None if subscriptions is False else ListenHandler(self._subscriptions),
    get_tool_input_schema=self._tool_input_schema,
    lifespan=lifespan_wrapper(self, lifespan) if lifespan else default_lifespan,
)
self._lowlevel_server.middleware.append(RequestStateBoundary(security, default_audience=self.name))
self._lowlevel_server.middleware.extend(middleware or ())
self._apply_extensions()
self._install_tool_call_handler()
```

`_handle_call_tool`, simplified:

```python
async def _handle_call_tool(ctx, params):
    context = Context(request_context=ctx, mcp_server=self, input_params=params, subscriptions=bus)
    try:
        return await self.call_tool(params.name, params.arguments or {}, context)
    except MCPError:
        raise
    except Exception as exc:
        return CallToolResult(content=[TextContent(text=str(exc))], is_error=True)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `name`, `title`, `description`, `instructions`, `version`, `icons` | `MCPServer(...)` | Identity sent to clients. |
| `tools`, `resources` | `MCPServer(...)` | Pre-built registrations in addition to decorators. |
| `extensions` | `MCPServer(...)` | Extensions to enable; their tools and resources are added and their methods registered. |
| `subscriptions` | `MCPServer(...)` | Bus for listen streams; `False` disables `subscriptions/listen`. |
| `middleware` | `MCPServer(...)` | User middleware, inside the SDK's built-ins, outermost first. |
| `resource_security` | `MCPServer(...)`, `@server.resource(..., security=...)` | Path-safety default for template parameters. |
| `request_state_security` | `MCPServer(...)` | Key and audience for sealed `requestState`. |
| `cache_hints` | `MCPServer(...)` | Default `ttlMs`/`cacheScope` per method. |
| `structured_output` | `@server.tool(...)` | Force structured or unstructured output; default auto-detects from the return annotation. |
| `meta`, `icons`, `annotations`, `title` | decorators | Per-component metadata sent in list results. |
| `transport`, `host`, `port`, `json_response`, `stateless_http`, `max_sessions`, ... | `run(...)`, `streamable_http_app(...)` | Transport options (see §10). |
| `auth`, `token_verifier`, `auth_server_provider` | `MCPServer(...)` | HTTP authorization (see §12). |

## How it connects

- **To §08:** every handler here is registered on the low-level `Server`; `ServerRequestContext` is what the `Context` wraps.
- **To §10:** `run_stdio_async`, `sse_app` and `streamable_http_app` are the transports this layer starts.
- **To §12:** `auth=`, `token_verifier=` and `auth_server_provider=` are passed down to the ASGI apps and the authorization routes.
- **To §11:** `extensions=` enables extension methods, tools and resources; `_apply_extensions` registers them on the low-level server.
- **To §13:** the `Resolve`/`Elicit`/`Sample` machinery is where multi-round-trip input is consumed by ordinary functions.
- **To §03:** `InputRequiredResult` returned by a tool is serialized by the runner like any other result.

## Not confirmed

- `resolve.py`, `func_metadata.py` and the resource/prompt managers are described from their public behavior and the parts I read in full; I did not read all 846 + 714 lines of the first two.
- I did not run a decorated server end to end; the flow is from the code.
- `FastMCP` remains importable from `server/fastmcp.py`, but I did not check for deprecation warnings on that import.
