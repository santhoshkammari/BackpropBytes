# 01. Entrypoints, packaging and the CLI

> Scope: `pyproject.toml`, `src/mcp/__init__.py`, `src/mcp/_method.py`, `src/mcp/cli/` (`cli.py`, `claude.py`), `src/mcp/server/__main__.py`, `src/mcp/client/__main__.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph INSTALL["What pip or uv installs"]
        MCP["distribution mcp (src/mcp)"]
        TYPES["distribution mcp-types (src/mcp-types)"]
    end
    subgraph SCRIPTS["Entry points"]
        CONSOLE["console script: mcp = mcp.cli:app"]
        MSERVER["python -m mcp.server"]
        MCLIENT["python -m mcp.client"]
        MODCLI["python -m mcp.cli"]
    end
    subgraph CLI["mcp CLI (typer app)"]
        V["mcp version"]
        DEV["mcp dev file.py[:object]"]
        RUN["mcp run file.py[:object] --transport ..."]
        INST["mcp install file.py[:object]"]
    end
    MCP --> CONSOLE
    MCP --> MSERVER
    MCP --> MCLIENT
    MCP --> MODCLI
    CONSOLE --> CLI
    DEV --> INSPECTOR["npx @modelcontextprotocol/inspector + uv run mcp run"]
    RUN --> IMPORT["import the file, find MCPServer, call server.run()"]
    INST --> CLAUDE["write Claude Desktop claude_desktop_config.json"]
    MSERVER --> DEMO["demo low-level Server over stdio"]
    MCLIENT --> CONNECT["argparse client: stdio command or SSE URL"]
```

The SDK is one Python package with several doors. A developer can import it, run the installed `mcp` command, or run a module with `python -m`. Each door exists for a different person: `mcp` for local development, `python -m mcp.server` for a zero-config demo, `python -m mcp.client` for a quick manual client, and the import surface for real applications.

## What this part does

**What goes in:** a Python file that defines an `MCPServer`, a command line, or a plain `import mcp` in application code.

**What comes out:**
- The public import surface: `Client`, `ClientSession`, `MCPServer` (re-exported from `mcp.server`), `ServerSession`, `stdio_client`, `stdio_server`, the core wire models, `UriTemplate`, the error classes, and `Method`.
- A `mcp` console command with four subcommands.
- Two small runnable modules for demos and manual testing.

**Why it is split this way:** the library must stay importable without the CLI dependencies. `typer` and `python-dotenv` are the optional `cli` extra; `rich` is another extra; `pyyaml` is the `skills` extra. `mcp/cli/cli.py` imports `typer` inside a `try` and exits with a clear message if it is missing.

## File map

| Path | One line |
|---|---|
| `pyproject.toml` | Package metadata, extras (`rich`, `cli`, `skills`), the `mcp` console script, workspace members (`mcp-types`, examples), and the exact runtime dependencies. |
| `src/mcp/__init__.py` | The public API: re-exports from `mcp_types`, `Client`, `ClientSession`, `ServerSession`, stdio helpers, errors, `UriTemplate`, `Method`. |
| `src/mcp/_method.py` | `Method`: a custom request or notification declared once, with `server_binding()` and `client_binding()` for extensions. |
| `src/mcp/cli/__init__.py` | `from .cli import app`; `python -m mcp.cli` runs it. |
| `src/mcp/cli/cli.py` | The typer app: `version`, `dev`, `run`, `install`; file-spec parsing and server import. |
| `src/mcp/cli/claude.py` | Claude Desktop integration: config path per OS, `mcp_requirement()`, `update_claude_config()`. |
| `src/mcp/server/__main__.py` | A 23-line demo: low-level `Server("mcp")` over stdio, run with `anyio.run(..., backend="trio")`. |
| `src/mcp/client/__main__.py` | An argparse client: connect to a command (stdio) or an http(s) URL (SSE), initialize, log messages. |

There is no `src/mcp/__main__.py` at this commit; `python -m mcp` is not an entrypoint. The module entrypoints are `mcp.cli`, `mcp.server` and `mcp.client`.

## How it works, step by step

### The import surface

`mcp/__init__.py` is the compatibility contract. It imports about 60 wire models from `mcp_types`, then binds `mcp.types` as a submodule (so `import mcp; mcp.types.Tool` works, as in v1), then imports the SDK objects: `Client`, `ClientSession`, `ClientSessionGroup`, `StdioServerParameters`, `stdio_client`, `ServerSession`, `stdio_server`, the error family, `UriTemplate`, `InvalidUriTemplate`, `Method`, and `InputRequiredRoundsExceededError`.

`__all__` lists every public name. The module does no work except imports and one alias: `Role` from `mcp_types` is re-exported as `SamplingRole`, to avoid clashing with other `Role` names in user code.

### The `Method` declaration

`Method` is how extensions declare custom traffic without touching core dispatch:

```python
SAVE = Method("com.example/editing/save", SaveParams, SaveResult)
```

Its fields are `name` (the wire string), `params_type`, `result_type` (None means notification), and a keyword-only `name_param` (the param mirrored into the `Mcp-Name` HTTP header for 2026-era requests).

Two bindings attach behavior:

- `server_binding(handler, protocol_versions=None)` returns a `MethodBinding` for an extension's `methods()`. The handler receives `(ctx, params)`. Invalid params become `INVALID_PARAMS`; a result that fails `result_type` is logged and answered with `INTERNAL_ERROR`.
- `client_binding(handler)` returns a `NotificationBinding` for a client extension's notifications, and rejects a request method.

`_check_not_core()` refuses to bind a name that already exists in `MONOLITH_REQUESTS` or `MONOLITH_NOTIFICATIONS`: core methods are changed with middleware, not redeclared. It runs at binding time, not construction, so code that only *sends* a method still works if the protocol later adopts the name.

### The `mcp` CLI

`pyproject.toml` maps the console script to `mcp.cli:app`. The typer app has four commands.

| Command | Arguments and options | What it does |
|---|---|---|
| `mcp version` | none | Prints the installed distribution version, or exits 1 if unknown. |
| `mcp dev` | `file_spec`, `-e/--with-editable DIR`, `--with PKG` (repeatable) | Runs the server in the MCP Inspector. |
| `mcp run` | `file_spec`, `-t/--transport stdio\|sse\|streamable-http` | Imports the server and calls `server.run(transport=...)`. |
| `mcp install` | `file_spec`, `-n/--name`, `-e/--with-editable`, `--with`, `-v/--env-var KEY=VALUE`, `-f/--env-file` | Writes or updates Claude Desktop's config. |

`file_spec` is `path/to/server.py` or `path/to/server.py:object_name`. `_parse_file_path` handles the Windows drive-letter case (`C:\...`) by splitting on the last colon only after the drive letter. It resolves the path and exits with a message if the file is missing or is not a file.

`_import_server`:

1. Puts the file's parent directory at the front of `sys.path`.
2. Loads the module with `importlib.util.spec_from_file_location("server_module", file)`.
3. If no object name was given, tries `mcp`, then `server`, then `app`.
4. Checks each candidate is an `MCPServer`. If it is a low-level `Server`, it warns that only `MCPServer` is supported.
5. Exits with guidance if nothing valid is found.

`mcp dev` then builds a command for the Inspector:

```mermaid
sequenceDiagram
    participant U as Developer
    participant CLI as mcp dev
    participant UV as uv
    participant NPX as npx
    participant I as MCP Inspector
    U->>CLI: mcp dev server.py
    CLI->>CLI: parse file spec, import MCPServer
    CLI->>CLI: with_packages += server.dependencies
    CLI->>UV: uv run --with mcp==<version> --with ... mcp run server.py
    CLI->>NPX: npx @modelcontextprotocol/inspector <uv command>
    NPX->>I: start UI
    I->>UV: spawn server over stdio
```

`_build_uv_command` pins `mcp` to the running version via `claude.mcp_requirement()`: `uv run --with mcp` would otherwise resolve the latest stable release in a fresh environment, which may not be the version the developer is testing. Source builds (`.dev` or `+local` version segments) and missing metadata fall back to the unpinned form, because those versions are not on PyPI.

`mcp install` finds Claude Desktop's config directory per OS (`%APPDATA%\Claude`, `~/Library/Application Support/Claude`, `$XDG_CONFIG_HOME/Claude` or `~/.config/Claude`) and edits `claude_desktop_config.json`. It adds a server entry whose command is the absolute `uv` path and whose args are `run --frozen --with mcp[cli]==<version> ... mcp run <absolute file spec>`. Existing environment variables are merged, with newly supplied ones winning. If the server can be imported, its `dependencies` are added to the package list; if not, the file stem becomes the server name.

### The two `-m` modules

`python -m mcp.server` is a demo, not a product entrypoint. It builds a low-level `Server("mcp")` with no handlers, opens `stdio_server()`, and runs it under trio. It also silences warnings and sets logging to INFO.

`python -m mcp.client` is a manual test client. Its argparse takes `command_or_url`, extra args, and repeatable `-e KEY VALUE`. If the string parses as http(s), it uses `sse_client`; otherwise it builds `StdioServerParameters` and uses `stdio_client`. Then it opens a `ClientSession` with a message handler that logs each incoming message, and calls `initialize()`.

## Key data structures

| Type | Module | Fields | Role |
|---|---|---|---|
| `Method[ParamsT, ResultT]` | `_method.py` | `name`, `params_type`, `result_type`, `name_param` | One custom request or notification declaration. |
| `MethodBinding` | `server/extension.py` | method, params type, handler, versions | What an extension registers on the server. |
| `NotificationBinding` | `client/extension.py` | method, params type, handler | What a client extension registers for notifications. |
| `StdioServerParameters` | `client/stdio.py` | `command`, `args`, `env`, `cwd`, ... | How the client launches a server subprocess (see §06). |

## Pseudocode

`_parse_file_path`, simplified:

```python
def parse_file_path(file_spec):
    windows_drive = len(file_spec) > 1 and file_spec[1] == ":"
    rest = file_spec[2:] if windows_drive else file_spec
    if ":" in rest:
        file_str, server_object = file_spec.rsplit(":", 1)
    else:
        file_str, server_object = file_spec, None
    path = Path(file_str).expanduser().resolve()
    if not path.exists() or not path.is_file():
        exit_with_error()
    return path, server_object
```

`mcp dev`, simplified:

```python
def dev(file_spec, with_editable=None, with_packages=[]):
    file, obj = parse_file_path(file_spec)
    try:
        server = import_server(file, obj)
    except ImportError:
        if not (with_packages or with_editable):
            raise
    else:
        with_packages = list(set(with_packages + server.dependencies))
    uv_cmd = ["uv", "run", "--with", mcp_requirement()]
    for pkg in with_packages: uv_cmd += ["--with", pkg]
    if with_editable: uv_cmd += ["--with-editable", str(with_editable)]
    uv_cmd += ["mcp", "run", file_spec]
    subprocess.run([npx_command(), "@modelcontextprotocol/inspector", *uv_cmd], check=True)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `[cli]` extra | install | Adds `typer` and `python-dotenv`, needed for `mcp` commands. |
| `[rich]` extra | install | Adds `rich` (used by the high-level server's logging helpers). |
| `[skills]` extra | install | Adds `pyyaml` for the Skills extension. |
| `--with-editable`, `--with` | `mcp dev`, `mcp install` | Extra packages in the spawned environment. |
| `--transport` | `mcp run` | `stdio` (default), `sse`, `streamable-http`. |
| `--env-var`, `--env-file` | `mcp install` | Environment for the Claude Desktop entry, merged with existing values. |
| `--name` | `mcp install` | Server key in the Claude config. |
| `:object` suffix | every command | Which `MCPServer` object to use. |

## How it connects

- **To §09:** `mcp dev`, `mcp run` and `mcp install` all end in `MCPServer.run()`, and `_import_server` rejects anything that is not an `MCPServer`.
- **To §06:** `python -m mcp.client` wires `stdio_client` or `sse_client` into `ClientSession`.
- **To §08:** `python -m mcp.server` builds the low-level `Server` and runs it on `stdio_server`.
- **To §02:** `mcp/__init__.py` re-exports wire models from `mcp_types`.
- **To §13:** `Method` is the declaration type extension authors use for custom methods.

## Not confirmed

- The `mcp install` path targets Claude Desktop only. I did not find another host integration in this package at this commit.
- `mcp run` is marked `pragma: no cover` in the source, so its error path is not exercised by the repo's own tests. I read the code but did not run the CLI.
