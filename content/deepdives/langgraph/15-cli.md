# 15. The CLI: `langgraph.json`, dev, build, dockerfile

> Scope: `libs/cli/langgraph_cli/cli.py`, `config.py`, `schemas.py`, `docker.py`, `templates.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart LR
    J["langgraph.json"] --> V["validate_config_file<br/>(schemas.Config)"]
    V --> C["normalized config<br/>graphs, dependencies, env,<br/>store, auth, http, checkpointer"]
    C --> DEV["langgraph dev<br/>hot reload + debugger"]
    C --> DF["langgraph dockerfile<br/>Dockerfile OR docker-compose.yml"]
    C --> B["langgraph build<br/>docker image"]
    C --> P["langgraph prepare<br/>docker-compose.yml + stdin"]
    B --> UP["langgraph up<br/>(deprecated)"]
    P --> UP
    DEV --> API["langgraph_api<br/>Agent Server (external package)"]
```

## What this part does

The CLI turns a `langgraph.json` project file into a running server. It validates the config, resolves dependencies (including local paths and `uv.lock`), and either runs the in-process development server or generates the Docker assets that a deployment uses.

At this commit, `up` is deprecated: local development is `langgraph dev`, production is `langgraph build` plus a deployment (LangSmith or a standalone Agent Server).

## File map

| Path | Lines | What it does |
|---|---|---|
| `langgraph_cli/cli.py` | 1102 | Click commands: `up`, `build`, `dockerfile`, `dev`, `validate`, `new`, `prepare`, `deploy`. |
| `langgraph_cli/config.py` | 1933 | Config validation, path rewriting, local dependency handling, Dockerfile generation. |
| `langgraph_cli/schemas.py` | 819 | Typed shape of `langgraph.json` (`Config`, `HttpConfig`, ...) and JSON schema export. |
| `langgraph_cli/deploy.py` | 3278 | The `deploy` command group (deployment management against a control plane). |
| `langgraph_cli/uv_lock.py` | 1062 | Resolves Python dependencies with `uv.lock` for reproducible images. |
| `langgraph_cli/docker.py` | 371 | Docker/Compose capability detection and helpers. |
| `langgraph_cli/host_backend.py` | 553 | Host-mode backend used by `deploy`. |
| `langgraph_cli/templates.py` | 186 | Templates for `langgraph new`. |
| `langgraph_cli/archive.py` | 138 | Build archives for deployment upload. |
| `langgraph_cli/exec.py` | 177 | Subprocess helpers. |
| `langgraph_cli/dependency_tracking.py` | 141 | Which files affect which build step. |

## How it works, step by step

### `langgraph.json`

Validated by `validate_config_file` → `validate_config` against `schemas.Config`. Unknown keys are rejected (`get_unknown_keys`). Main keys:

```text
graphs          {"agent": "./src/agent.py:graph", "node": {"path": ..., "node": ...}}
dependencies    ["."], ["langgraph"], ["git+https://..."] or local paths
env             ".env" or {KEY: VALUE}
python_version  "3.11"+
node_version    "20"+ (JS graphs)
image_distro    base image distribution
dockerfile_lines extra Dockerfile lines
store, auth, encryption, priority, http, webhooks, ui, ui_config, checkpointer
disable_persistence
api_version     server version to pin
```

`graphs` entries are `"module:variable"` strings or dicts; `_is_node_graph` tells Python graphs from JS ones, which decides whether Python or Node is installed in the image. Paths are rewritten to the container layout (`_update_graph_paths`, `_update_auth_path`, ...), and local dependencies are assembled into `LocalDeps` (files that must be copied into the image).

### `langgraph dev`

Runs the Agent Server in development mode with hot reload and debugging. It validates the config, appends the project root and local dependency dirs to `sys.path`, and calls `langgraph_api.cli.run_server(...)` with the graph specs, reload flag, env, store, auth, priority, HTTP/UI/webhooks config, checkpointer and SSL options.

`langgraph_api` is **not in this repository**: it is installed separately (`pip install "langgraph-cli[inmem]"`). Without it, `dev` exits with an install hint. JS graph servers are rejected here (`npx @langchain/langgraph-cli` is the JS CLI).

### `build`, `dockerfile`, `prepare`, `up`

- **`build`**: resolve the base image (from `api_version` or the `langgraph-api` PyPI versions), compute the Dockerfile from the config, and run `docker build` with the project context and any extra build args.
- **`dockerfile <save_path>`**: write the generated Dockerfile, or a `docker-compose.yml` when `--docker-compose` is used. `_get_docker_ignore_content` writes a `.dockerignore`.
- **`prepare`**: print the docker-compose command and its stdin YAML for `up`.
- **`up`** (deprecated): check Docker capabilities, call `prepare`, then `docker compose up`. It requires `LANGSMITH_API_KEY` for the local dev server or `LANGGRAPH_CLOUD_LICENSE_KEY` for production. It prints the API URL, docs URL and LangGraph Studio link once the server reports "Application startup complete".

### `validate`, `new`, `deploy`

- `validate`: parse and check `langgraph.json` only.
- `new [path] [--template]`: scaffold a project from a template.
- `deploy`: a command group for managing deployments through the control plane (`deploy.py`, the largest file in the CLI).

### Docker generation

`config.py` builds a multi-stage Dockerfile: a base image with Python/Node, dependency installation (pip, uv, or the `uv.lock` path), a copy of the project and local dependencies, environment variables, and the `langgraph_api` entrypoint. `docker.py` detects whether Compose exists as a plugin or standalone binary and what BuildKit capabilities are available.

## Key data structures

```text
Config (TypedDict)
  graphs, dependencies, env, python_version, node_version, image_distro,
  dockerfile_lines, store, auth, encryption, priority, http, webhooks,
  ui, ui_config, checkpointer, disable_persistence, api_version, base_image

LocalDeps (NamedTuple)
  the local files and packages that must go into the build context

capabilities (docker.py)
  compose_type : "plugin" | "standalone" | None
  buildkit     : bool
```

## Pseudocode

```python
@cli.command("dev")
def dev(host, port, no_reload, config, ...):
    config_json = validate_config_file(Path(config))
    sys.path.append(os.getcwd())
    for dep in config_json.get("dependencies", []):
        if (Path(os.getcwd()) / dep).is_dir():
            sys.path.append(dep)
    run_server(host, port, not no_reload, config_json["graphs"],
               env=config_json.get("env"), store=config_json.get("store"),
               auth=config_json.get("auth"), checkpointer=config_json.get("checkpointer"),
               ...)


@cli.command("build")
def build(config, pull, base_image, api_version, ...):
    capabilities = docker.check_capabilities(runner)
    dockerfile, config_json = config.prepare_dockerfile(...)     # normalized config
    runner.run(["docker", "build", "-t", tag, "-f", dockerfile_path, ...])
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `--config` | every command | Path to `langgraph.json` (default in cwd). |
| `--port` | `dev`, `up` | Server port (default 2024). |
| `--no-reload` | `dev` | Disable hot reload. |
| `--tunnel` | `dev` | Expose the server through a tunnel (cannot combine with SSL). |
| `--ssl-certfile`, `--ssl-keyfile` | `dev` | Serve over HTTPS; both required together. |
| `--postgres-uri` | `up` | Use an external Postgres instead of the bundled one. |
| `--pull`, `--base-image`, `--api-version` | `build`, `up`, `dockerfile` | Base image resolution. |
| `--docker-compose` | `dockerfile` | Emit a compose file instead of a Dockerfile. |
| `dependency_tracking` | project | Which files invalidate the build. |

## How it connects

- §04: the graphs listed in `langgraph.json` are the `Pregel` objects the server runs.
- §08 and §14: `checkpointer`, `store` and `auth` in the config choose the persistence backends.
- §13: the server started here is what `RemoteGraph` and the SDK talk to.
- §16: `libs/cli` is one of the packages in the monorepo layout.

## Not confirmed

- `deploy.py` (3278 lines) was read at a high level; individual deploy subcommands are not documented here.
- The exact `api_version` → base image resolution depends on live PyPI metadata at build time and was not exercised.

